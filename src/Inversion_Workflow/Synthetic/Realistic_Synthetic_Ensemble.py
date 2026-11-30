"""Ensembles of realistic synthetic surveys, inverted with Gauss-Newton.

Each realization generates DOGs 1, 3 and 4 from one seed and inverts each DOG for
position, time bias, one dc and optionally drift, with the lever arm fixed or free.
Position errors (ENU, cm), formal sds, clock and dc estimates and residual
statistics go to ``OUTPUT_DIR/<experiment><label>.csv`` (one row per realization and
DOG) and one npz per realization, ``<label>`` naming the ocean model and track when
they are not the defaults (``run_label``). Set the config block and run.
"""

import csv
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from acoustics.synthetic_esv_tables import ESV_GENERATE, ESV_MODERATE
from bermuda_data import PROJECT_ROOT, gps_data_path, gps_output_path
from Inversion_Workflow.Forward_Model.Calculate_Times_Bias import (
    NOMINAL_SOUND_SPEED_MPS,
)
from Inversion_Workflow.Forward_Model.Find_ESV import load_esv_table
from Inversion_Workflow.Forward_Model.Find_Transponder import findTransponder
from Inversion_Workflow.Inversion.Numba_xAline_Geiger_bias import (
    final_bias_geiger,
    gauss_newton_offset_search,
    initial_bias_geiger,
)
from Inversion_Workflow.MCMC_Functions.MCMC_sampler import ALT_BLOCK_S, time_block_mask
from Inversion_Workflow.Synthetic.Realistic_Synthetic import (
    GPS1_TO_OTHERS,
    enu_rotation,
    realistic_synthetic,
)

# Config
EXPERIMENT = "coverage"  # see experiment_cells
OCEAN_MODEL = "glorys"  # key of OCEAN_MODELS
TRACK = "bermuda"  # "bermuda" | "cross"
N_REALIZATIONS = 10
FIRST_SEED = 0
N_WORKERS = 10
DOGS = (1, 3, 4)
# Surveys are generated with the cast-2 profile. Full-preset cells invert with the
# cast-2 profile heaved 10 m at the thermocline (``PROFILE_ERROR``), as the real
# inversion's profile is itself uncertain; cells of one source alone use cast 2.
GENERATION_TABLE = ESV_GENERATE
INVERSION_TABLE = ESV_GENERATE
PROFILE_ERROR_TABLE = ESV_MODERATE
PROFILE_ERROR = {"esv_table": PROFILE_ERROR_TABLE}
DOWNSAMPLE = 50
# The lever-free offset search needs more epochs: at 50 its integer-second test
# fails for about a quarter of the "random" preset DOGs.
OFFSET_SEARCH_DOWNSAMPLE = 10
# A fit that keeps fewer pairs than this has diverged; it is recorded as failed.
MIN_PAIRS = 100
START_POSITION_SD_M = 20.0
LEVER_START_SD_M = 0.3
OUTPUT_DIR = gps_output_path("Realistic_Synthetic")

# The sources the acoustic data cannot constrain, from two ocean models at the site
# on 16 June 2020, GLORYS12 (Copernicus GLOBAL_MULTIYEAR_PHY_001_030, daily) and
# HYCOM GOFS 3.1 (GLBy0.08 expt_93.0, 3-hourly): depth-mean current (E, N m/s) and
# the plane-fit horizontal gradient of the ESV (E, N m/s per km; HYCOM the mean of
# 00 and 12 UTC). They agree on direction and differ 3-4x in size.
OCEAN_MODELS = {
    "glorys": {
        "current_mps": (0.016, -0.026),
        "dc_gradient_mps_per_km": (-0.0027, 0.0007),
    },
    "hycom": {
        "current_mps": (0.015, -0.111),
        "dc_gradient_mps_per_km": (-0.0067, -0.0051),
    },
}
COMMON = {
    "drift_rate_s_per_s": 1e-9,  # CSAC frequency offsets are 1e-10 to 1e-9
    "transmit_delay_s": 30e-6,  # tens of microseconds
    "gnss_common_sd_m": (0.02, 0.02, 0.05),  # kinematic PPP; guess
    "gnss_common_tau_s": 1800.0,
    "gnss_relative": "real_misfit",
    "timing_noise_s": 20e-6,  # receive side
    "dropouts": "real_pattern",
}
PRESETS = {
    # dc(t) shaped like our own estimate.
    "observed": {**COMMON, "dc_series": "observed"},
    # dc(t) as a random walk with the increment size of the observed series.
    "random": {
        **COMMON,
        "dc_series": "random_walk",
        "dc_random_walk_mps_per_sqrt_h": 0.023,
    },
}
# Knob groups for the error budget: switched on alone, or off from the full preset.
BUDGET_GROUPS = {
    "dc_series": ("dc_series", "dc_random_walk_mps_per_sqrt_h"),
    "dc_gradient": ("dc_gradient_mps_per_km",),
    "current": ("current_mps",),
    "clock_drift": ("drift_rate_s_per_s",),
    "transmit_delay": ("transmit_delay_s",),
    "gnss_common": ("gnss_common_sd_m",),
    "gnss_relative": ("gnss_relative",),
    "timing_noise": ("timing_noise_s",),
    "dropouts": ("dropouts",),
}


def full_preset(name, ocean_model="glorys", track="bermuda"):
    """Knobs of preset ``name`` with the current and gradient of ``ocean_model``,
    sailing ``track``. The cross keeps every ping: the real dropout pattern belongs
    to the Bermuda track."""
    knobs = {**PRESETS[name], **OCEAN_MODELS[ocean_model], "track": track}
    if track == "cross":
        del knobs["dropouts"]
    return knobs


def preset_group_knobs(preset, group, ocean_model="glorys", track="bermuda"):
    """Knobs of one budget group, taken from the full preset (may be empty)."""
    full = full_preset(preset, ocean_model, track)
    return {key: full[key] for key in BUDGET_GROUPS[group] if key in full}


def run_label(ocean_model="glorys", track="bermuda"):
    """Suffix of cell and file names: "" for GLORYS on the Bermuda track."""
    if ocean_model not in OCEAN_MODELS or track not in ("bermuda", "cross"):
        raise ValueError(
            f"ocean_model must be one of {list(OCEAN_MODELS)} and track 'bermuda' or "
            f"'cross'; got {ocean_model!r}, {track!r}"
        )
    return ("" if ocean_model == "glorys" else f"_{ocean_model}") + (
        "" if track == "bermuda" else f"_{track}"
    )


def experiment_cells(experiment, ocean_model="glorys", track="bermuda"):
    """List of (cell name, knobs, inversion settings) for an experiment.

    ``ocean_model`` sets the current and gradient of the preset-based experiments
    (the "currents" sweep sets its own); every cell sails ``track``. Cells with the
    full preset also invert with ``PROFILE_ERROR``. Cell names end in ``run_label``.
    """
    lever_fixed = {"lever": "lever_fixed", "clock_drift": False}
    cells = []
    if experiment == "coverage":
        for preset in PRESETS:
            knobs = full_preset(preset, ocean_model, track)
            for lever in ("lever_fixed", "lever_free"):
                for drift in (False, True):
                    name = f"{preset}_{lever}" + ("_drift" if drift else "")
                    settings = {"lever": lever, "clock_drift": drift, **PROFILE_ERROR}
                    cells.append((name, knobs, settings))
    elif experiment == "budget":
        for preset in PRESETS:
            knobs = full_preset(preset, ocean_model, track)
            cells.append((f"{preset}_all", knobs, {**lever_fixed, **PROFILE_ERROR}))
            for group in BUDGET_GROUPS:
                alone = preset_group_knobs(preset, group, ocean_model, track)
                if not alone:  # dropouts on the cross
                    continue
                cells.append((f"{preset}_only_{group}", alone, lever_fixed))
                without = {key: v for key, v in knobs.items() if key not in alone}
                settings = {**lever_fixed, **PROFILE_ERROR}
                cells.append((f"{preset}_without_{group}", without, settings))
                # Is a drift recovered alone, and does dc(t) alone produce one?
                if group in ("clock_drift", "dc_series"):
                    drift = {"lever": "lever_fixed", "clock_drift": True}
                    cells.append((f"{preset}_only_{group}_drift", alone, drift))
            only_profile = {**lever_fixed, **PROFILE_ERROR}
            cells.append((f"{preset}_only_esv_profile", {}, only_profile))
            cells.append((f"{preset}_without_esv_profile", knobs, lever_fixed))
    elif experiment == "halfsplit":
        # Each half of the survey inverted alone, as the real-data half-split: is
        # the half-to-half spread a fair measure of the error?
        for preset in PRESETS:
            for half in (1, 2):
                settings = {
                    "lever": "lever_free",
                    "clock_drift": False,
                    "half": half,
                    **PROFILE_ERROR,
                }
                knobs = full_preset(preset, ocean_model, track)
                cells.append((f"{preset}_half{half}", knobs, settings))
            # Alternating 15-min blocks, as the real-data ar1_common30_alt15a/b runs.
            for parity, name in ((0, "a"), (1, "b")):
                settings = {
                    "lever": "lever_free",
                    "clock_drift": False,
                    "alt_block": (ALT_BLOCK_S, parity),
                    **PROFILE_ERROR,
                }
                knobs = full_preset(preset, ocean_model, track)
                cells.append((f"{preset}_alt15{name}", knobs, settings))
    elif experiment == "currents":
        for speed in (0.0, 0.02, 0.05, 0.10):
            for direction_deg in (0, 90, 180, 270):
                if speed == 0 and direction_deg:
                    continue
                angle = np.radians(direction_deg)
                current = (speed * np.sin(angle), speed * np.cos(angle))
                name = f"current_{speed * 100:.0f}cmps_{direction_deg:03d}deg"
                cells.append((name, {"current_mps": current}, lever_fixed))
    else:
        raise ValueError(f"unknown experiment {experiment!r}")
    label = run_label(ocean_model, track)
    return [(name + label, {**knobs, "track": track}, st) for name, knobs, st in cells]


def load_table(name):
    """ESV table arrays (dz, angle, matrix) from Bermuda_Data/ESV_Tables."""
    dz_array, angle_array, esv_matrix = load_esv_table(
        gps_data_path(f"ESV_Tables/{name}.mat")
    )
    return dz_array, angle_array, np.ascontiguousarray(esv_matrix)


def invert(CDOG_data, GPS_Coordinates, GPS_data, start, lever_start, settings, tables):
    """Gauss-Newton inversion on decimated epochs, then ``final_bias_geiger`` on all.

    ``settings["lever"]`` is "lever_fixed" (keep ``lever_start``) or "lever_free"
    (``gauss_newton_offset_search``). Returns ``(estimate, offset, lever, pairs,
    transponder)`` with ``estimate`` = [x, y, z, time_bias, esv_bias(, drift_rate)]
    and ``pairs`` the rest of the ``final_bias_geiger`` output.
    """
    drift = settings["clock_drift"]
    ds = slice(None, None, DOWNSAMPLE)
    if settings["lever"] == "lever_fixed":
        lever = lever_start
        transponder = findTransponder(GPS_Coordinates[ds], GPS1_TO_OTHERS, lever)
        estimate, offset = initial_bias_geiger(
            start,
            CDOG_data,
            GPS_data[ds],
            transponder,
            *tables,
            real_data=True,
            clock_drift=drift,
        )
    else:
        ds = slice(None, None, OFFSET_SEARCH_DOWNSAMPLE)
        lever, offset, estimate, _ = gauss_newton_offset_search(
            CDOG_data,
            GPS_data[ds],
            GPS_Coordinates[ds],
            GPS1_TO_OTHERS,
            start,
            lever_start,
            *tables,
            real_data=True,
            clock_drift=drift,
        )
    transponder = findTransponder(GPS_Coordinates, GPS1_TO_OTHERS, lever)
    result = final_bias_geiger(
        estimate[:3],
        CDOG_data,
        GPS_data,
        transponder,
        offset,
        estimate[4],
        estimate[3],
        *tables,
        real_data=True,
        clock_drift=drift,
        drift_rate=estimate[5] if drift else 0.0,
    )
    return result[0], offset, lever, result[1:], transponder


def residual_summary(estimate, pairs, transponder, GPS_data, clock_drift):
    """Residual statistics and the formal ENU sd of the Gauss-Newton model, cm.

    Formal covariance sigma^2 (J^T J)^-1 with columns E, N, U, dt, dc (and drift);
    the AR(1) version multiplies it by (1 + phi) / (1 - phi), phi the lag-1
    autocorrelation of residuals of pairs 1 s apart.
    """
    CDOG_full, model_times, _, GPS_clock = pairs
    residual = model_times - CDOG_full
    emission = np.round(GPS_clock - model_times)
    epoch = np.clip(np.searchsorted(GPS_data, emission), 0, len(GPS_data) - 1)
    to_enu = enu_rotation()
    line = (transponder[epoch] - estimate[:3]) @ to_enu.T
    slant = np.linalg.norm(line, axis=1)
    c_eff = slant / model_times
    columns = [-line / slant[:, None] / c_eff[:, None], np.ones((len(slant), 1))]
    columns.append((-model_times / c_eff)[:, None])
    if clock_drift:
        t = GPS_data[epoch]
        columns.append(((t - 0.5 * (t.min() + t.max())) / 1e4)[:, None])
    J = np.hstack(columns)
    sigma = residual.std()
    # pinv: where the slant range barely changes, the dt and dc columns are collinear.
    scale = np.linalg.norm(J, axis=0)
    normal = (J / scale).T @ (J / scale)
    cov = sigma**2 * np.linalg.pinv(normal) / np.outer(scale, scale)
    consecutive = np.diff(GPS_data[epoch]) == 1
    phi = np.corrcoef(residual[:-1][consecutive], residual[1:][consecutive])[0, 1]
    sd_white = np.sqrt(np.diag(cov)[:3]) * 100
    elevation = np.degrees(np.arcsin(line[:, 2] / slant))
    hours = (GPS_data[epoch] - GPS_data[0]) / 3600.0
    residual_cm = residual * NOMINAL_SOUND_SPEED_MPS * 100
    time_bins = np.arange(0.0, 17.25, 0.25)
    slant_bins = np.arange(5000.0, 13500.0, 500.0)
    return {
        "condition_number": float(np.linalg.cond(normal)),
        "residual_rms_cm": float(residual_cm.std()),
        "residual_phi_1s": float(phi),
        "n_pairs": int(len(residual)),
        "sd_white_cm": sd_white,
        "sd_ar1_cm": sd_white * np.sqrt((1 + phi) / (1 - phi)),
        "elevation_min_deg": float(elevation.min()),
        "residual_by_time_cm": binned_mean(hours, residual_cm, time_bins),
        "residual_by_slant_cm": binned_mean(slant, residual_cm, slant_bins),
    }


def binned_mean(x, y, edges):
    """Mean of y in bins of x (nan where empty)."""
    index = np.digitize(x, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        if np.any(index == b):
            out[b] = y[index == b].mean()
    return out


def run_realization(task):
    """Generate one survey (three DOGs) and invert each DOG; return CSV rows."""
    experiment, cell, knobs, settings, seed = task
    tables_gen = load_table(GENERATION_TABLE)
    tables_inv = load_table(settings.get("esv_table", INVERSION_TABLE))
    to_enu = enu_rotation()
    rows, arrays = [], {}
    for DOG_num in DOGS:
        CDOG_data, CDOG, GPS_Coordinates, GPS_data, _, truth = realistic_synthetic(
            DOG_num, knobs, seed, *tables_gen
        )
        rng = np.random.default_rng([seed, DOG_num, 2000])
        start = CDOG + rng.normal(0.0, START_POSITION_SD_M, 3)
        lever_start = truth["lever"].copy()
        if settings["lever"] == "lever_free":
            lever_start += rng.normal(0.0, LEVER_START_SD_M, 3)
        row = {"experiment": experiment, "cell": cell, "seed": seed, "DOG": DOG_num}
        if settings.get("half"):
            # Split at the median GPS epoch; the DOG still hears every ping.
            first = GPS_data < np.median(GPS_data)
            half = first if settings["half"] == 1 else ~first
            GPS_Coordinates, GPS_data = GPS_Coordinates[half], GPS_data[half]
        if settings.get("alt_block"):
            block_s, parity = settings["alt_block"]
            keep = time_block_mask(GPS_data, block_s, parity)
            GPS_Coordinates, GPS_data = GPS_Coordinates[keep], GPS_data[keep]
        try:
            estimate, offset, lever, pairs, transponder = invert(
                CDOG_data, GPS_Coordinates, GPS_data, start, lever_start, settings,
                tables_inv,
            )  # fmt: skip
            if len(pairs[0]) < MIN_PAIRS:
                raise ValueError(f"{len(pairs[0])} pairs after the final fit")
            summary = residual_summary(
                estimate, pairs, transponder, GPS_data, settings["clock_drift"]
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            row["failed"] = str(error)[:80]
            rows.append(row)
            continue
        error_enu_cm = to_enu @ (estimate[:3] - CDOG) * 100
        row.update(
            {
                "failed": "",
                "E_err_cm": error_enu_cm[0],
                "N_err_cm": error_enu_cm[1],
                "U_err_cm": error_enu_cm[2],
                "E_sd_white_cm": summary["sd_white_cm"][0],
                "N_sd_white_cm": summary["sd_white_cm"][1],
                "U_sd_white_cm": summary["sd_white_cm"][2],
                "E_sd_ar1_cm": summary["sd_ar1_cm"][0],
                "N_sd_ar1_cm": summary["sd_ar1_cm"][1],
                "U_sd_ar1_cm": summary["sd_ar1_cm"][2],
                "dt_err_us": (offset - estimate[3] - truth["dt_s"]) * 1e6,
                "wrong_second": int(np.round(offset - estimate[3] - truth["dt_s"])),
                "dc_mps": estimate[4],
                "drift_ppb": estimate[5] * 1e9 if settings["clock_drift"] else np.nan,
                "lever_x_err_cm": (lever[0] - truth["lever"][0]) * 100,
                "lever_y_err_cm": (lever[1] - truth["lever"][1]) * 100,
                "lever_z_err_cm": (lever[2] - truth["lever"][2]) * 100,
                "residual_rms_cm": summary["residual_rms_cm"],
                "residual_phi_1s": summary["residual_phi_1s"],
                "n_pairs": summary["n_pairs"],
                "elevation_min_deg": summary["elevation_min_deg"],
                "condition_number": summary["condition_number"],
            }
        )
        for name, delay in truth["delay_s"].items():
            row[f"delay_rms_us_{name}"] = float(np.sqrt(np.mean(delay**2)) * 1e6)
        rows.append(row)
        arrays[f"DOG{DOG_num}_residual_by_time_cm"] = summary["residual_by_time_cm"]
        arrays[f"DOG{DOG_num}_residual_by_slant_cm"] = summary["residual_by_slant_cm"]
        arrays[f"DOG{DOG_num}_dc_mps"] = truth["dc_mps"][::60]
    out = OUTPUT_DIR / experiment
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"{cell}_seed{seed:04d}.npz",
        seed=seed,
        knobs=repr(knobs),
        settings=repr(settings),
        git_commit=GIT_COMMIT,
        **arrays,
    )
    return rows


def merge_task_csvs(experiment, ocean_model="glorys", track="bermuda"):
    """Join the per-task CSVs of a slurm array run into ``<name>_all.csv``.

    Reads ``<name>.csv`` (task 0) and every ``<name>_seed*.csv`` in ``OUTPUT_DIR``,
    ``<name>`` being the experiment plus ``run_label``. Raises if a (cell, seed,
    DOG) appears twice. Returns the path of the merged file.
    """
    name = experiment + run_label(ocean_model, track)
    paths = [OUTPUT_DIR / f"{name}.csv"] + sorted(OUTPUT_DIR.glob(f"{name}_seed*.csv"))
    data = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    repeated = data.duplicated(["cell", "seed", "DOG"])
    if repeated.any():
        raise ValueError(f"{repeated.sum()} repeated (cell, seed, DOG) rows in {name}")
    merged = OUTPUT_DIR / f"{name}_all.csv"
    data.to_csv(merged, index=False)
    print(f"{len(paths)} files, {len(data)} rows -> {merged}")
    return merged


def summary_table(csv_path):
    """Bias, rms and 95 % coverage per cell and DOG of an experiment CSV, in cm.

    Uses the fits that succeeded and found the right clock second (``n`` of them;
    ``n_excluded`` others). Horizontal bias is the length of the mean E, N error,
    vertical bias the mean U error; rms is about zero (the truth), so it includes
    the bias. Coverage is the fraction of components (E and N, or U) whose error is
    within 1.96 AR(1)-inflated formal sd. Writes ``<name>_summary.csv`` next to the
    input and returns the table.
    """
    csv_path = Path(csv_path)
    data = pd.read_csv(csv_path)
    good = (data["failed"].fillna("") == "") & (data["wrong_second"] == 0)
    rows = []
    for (cell, DOG_num), group in data.groupby(["cell", "DOG"], sort=False):
        fits = group[good[group.index]]
        horizontal = fits[["E_err_cm", "N_err_cm"]].to_numpy()
        horizontal_sd = fits[["E_sd_ar1_cm", "N_sd_ar1_cm"]].to_numpy()
        vertical = fits["U_err_cm"].to_numpy()
        rows.append(
            {
                "cell": cell,
                "DOG": DOG_num,
                "n": len(fits),
                "n_excluded": len(group) - len(fits),
                "horizontal_bias_cm": np.linalg.norm(horizontal.mean(axis=0)),
                "vertical_bias_cm": vertical.mean(),
                "horizontal_rms_cm": np.sqrt(np.mean(np.sum(horizontal**2, axis=1))),
                "vertical_rms_cm": np.sqrt(np.mean(vertical**2)),
                "horizontal_coverage_95": np.mean(
                    np.abs(horizontal) <= 1.96 * horizontal_sd
                ),
                "vertical_coverage_95": np.mean(
                    np.abs(vertical) <= 1.96 * fits["U_sd_ar1_cm"].to_numpy()
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(csv_path.with_name(f"{csv_path.stem}_summary.csv"), index=False)
    return table


def git_commit():
    """Short commit of the repository (with "-dirty" if files are modified)."""
    run = {"cwd": PROJECT_ROOT, "capture_output": True, "text": True}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], **run).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "src"], **run).stdout
    return commit.strip() + ("-dirty" if dirty.strip() else "")


GIT_COMMIT = git_commit()


def run_experiment(
    experiment,
    n_realizations,
    first_seed=0,
    n_workers=N_WORKERS,
    ocean_model="glorys",
    track="bermuda",
):
    """Run every cell of an experiment over seeds; write the CSV; return the rows."""
    tasks = [
        (experiment, cell, knobs, settings, seed)
        for cell, knobs, settings in experiment_cells(experiment, ocean_model, track)
        for seed in range(first_seed, first_seed + n_realizations)
    ]
    with Pool(n_workers) as pool:
        rows = [row for result in pool.imap(run_realization, tasks) for row in result]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    suffix = f"_seed{first_seed:04d}" if first_seed else ""
    path = OUTPUT_DIR / f"{experiment}{run_label(ocean_model, track)}{suffix}.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {path}")
    return rows


if __name__ == "__main__":
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # slurm/realistic_synthetic_array.sh sets these; locally the config above is used.
    experiment = os.environ.get("RS_EXPERIMENT", EXPERIMENT)
    n_realizations = int(os.environ.get("RS_SEEDS_PER_TASK", N_REALIZATIONS))
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    first_seed = FIRST_SEED + task * n_realizations
    n_workers = int(os.environ.get("RS_WORKERS", N_WORKERS))
    ocean_model = os.environ.get("RS_OCEAN_MODEL", OCEAN_MODEL)
    track = os.environ.get("RS_TRACK", TRACK)
    run_experiment(
        experiment, n_realizations, first_seed, n_workers, ocean_model, track
    )
