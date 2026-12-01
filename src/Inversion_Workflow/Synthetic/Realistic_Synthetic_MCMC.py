"""The final model on realistic synthetic surveys: accuracy and coverage.

Each seed generates one survey of DOGs 1, 3 and 4 (``PRESET`` with the current and
gradient of ``OCEAN_MODEL``, on ``TRACK``) and samples it with ``RUN_VARIANT`` of
``MCMC_sampler.RUN_VARIANTS``, using the NUTS sampler of MCMC_Numpyro.py. Only
inputs the real data supply from outside the sampler are replaced: the ESV table,
DOG prior centres (truth plus ``PRIOR_CENTER_ERROR_SD_M`` noise), alignment offsets
(truth rounded to ``OFFSET_ROUND_S``) and DOG 1's vessel positions for all DOGs.

The full preset is inverted with the wrong-profile ``PROFILE_ERROR_TABLE``. ``ONLY``
runs one error-budget group over the measurement floor, the floor alone ("floor"),
or the floor inverted with the wrong profile ("esv_profile"); these use the
correct profile otherwise.

``summarize_laplace`` writes ``OUTPUT_DIR/<run>_laplace.csv`` from the sampler's
Laplace approximation of each survey (seconds per survey): per seed and DOG, the
posterior mean error, sd, interval coverage, dc error and noise. Chains check it on
the first ``N_SURVEYS`` seeds: ``run_synthetic_chain`` writes
``OUTPUT_DIR/<run>_nuts/seed<seed>_chain<chain>.npz`` and ``summarize`` pools them
into ``<run>.csv`` with the same columns.
"""

import csv
import os
from multiprocessing import Pool

import numpy as np

from bermuda_data import gps_output_path
from Inversion_Workflow.MCMC_Functions.MCMC_Numpyro import nuts_config, run_chain
from Inversion_Workflow.MCMC_Functions.MCMC_sampler import (
    build_model,
    build_problem,
    derived_outputs,
    laplace_approximation,
    load_chain,
    RUN_VARIANTS,
    run_config,
    select_epochs,
)
from Inversion_Workflow.Synthetic.Realistic_Synthetic import (
    GPS1_TO_OTHERS,
    SITE_ORIGIN_ECEF,
    enu_rotation,
    realistic_synthetic,
)
from Inversion_Workflow.Synthetic.Realistic_Synthetic_Ensemble import (
    BUDGET_GROUPS,
    GENERATION_TABLE,
    INVERSION_TABLE,
    PROFILE_ERROR_TABLE,
    full_preset,
    load_table,
    preset_group_knobs,
)

# Config. slurm/submit_realistic_synthetic.sh sets these through SYN_PRESET,
# SYN_OCEAN_MODEL, SYN_TRACK, SYN_RUN and SYN_ONLY.
PRESET = os.environ.get("SYN_PRESET", "random")  # random | observed
OCEAN_MODEL = os.environ.get("SYN_OCEAN_MODEL", "glorys")  # glorys | hycom
TRACK = os.environ.get("SYN_TRACK", "bermuda")  # bermuda | cross
RUN_VARIANT = os.environ.get("SYN_RUN", "ar1_common30")
# None: the full preset. "floor", "esv_profile", or a BUDGET_GROUPS group other
# than the floor's.
ONLY = os.environ.get("SYN_ONLY") or None
FLOOR_GROUPS = ("timing_noise", "dropouts")
N_LAPLACE_SURVEYS = 200
N_LAPLACE_DRAWS = 4000
N_WORKERS = 10
# Surveys sampled with chains, to check the Laplace summary of the same seeds.
N_SURVEYS = 3
N_CHAINS = 2
FIRST_SEED = 0
# Sampler overrides, e.g. {"n_burn": 100, "n_samples": 100} for a quick check.
OVERRIDES = {}
DOGS = (1, 3, 4)
PRIOR_CENTER_ERROR_SD_M = 1.0
OFFSET_ROUND_S = 1e-3
OUTPUT_DIR = gps_output_path("MCMC_Synthetic")


def run_name():
    """Output folder name of the configured run."""
    model = "" if OCEAN_MODEL == "glorys" else f"_{OCEAN_MODEL}"
    only = "" if ONLY is None else f"_only_{ONLY}"
    return f"mcmc_{RUN_VARIANT}_{PRESET}_{TRACK}{only}{model}"


def survey_knobs():
    """Knobs of every survey of the run: the full preset, or the floor plus ONLY."""
    if ONLY is None:
        knobs = full_preset(PRESET, OCEAN_MODEL, TRACK)
    else:
        groups = [group for group in BUDGET_GROUPS if group not in FLOOR_GROUPS]
        if ONLY not in ("floor", "esv_profile", *groups):
            raise ValueError(
                f"SYN_ONLY must be 'floor', 'esv_profile' or one of {groups}; "
                f"got {ONLY!r}"
            )
        knobs = {}
        added = (ONLY,) if ONLY in groups else ()
        for group in FLOOR_GROUPS + added:
            knobs.update(preset_group_knobs(PRESET, group, OCEAN_MODEL, TRACK))
    return {**knobs, "track": TRACK}


def synthetic_problem(seed):
    """Sampler model, problem and truth for the survey of one seed."""
    knobs = survey_knobs()
    profile_error = ONLY in (None, "esv_profile")
    inversion_table = PROFILE_ERROR_TABLE if profile_error else INVERSION_TABLE
    tables_gen = load_table(GENERATION_TABLE)
    tables_inv = load_table(inversion_table)
    # All three DOGs are generated (and prior centres drawn) whatever DOGs the
    # variant samples, so a per-DOG run sees the joint run's survey.
    surveys = [realistic_synthetic(dog, knobs, seed, *tables_gen) for dog in DOGS]
    _, _, GPS_Coordinates, GPS_data, _, _ = surveys[0]
    rng = np.random.default_rng([seed, 3000])
    prior_error = rng.normal(0.0, PRIOR_CENTER_ERROR_SD_M, (len(DOGS), 3))
    dogs = run_config(RUN_VARIANT).get("dogs", list(DOGS))
    index = [DOGS.index(dog) for dog in dogs]
    surveys = [surveys[j] for j in index]
    truths = [survey[5] for survey in surveys]

    true_aug = np.array([survey[1] - SITE_ORIGIN_ECEF for survey in surveys])
    prior_aug = true_aug + prior_error[index]
    dt_true = np.array([truth["dt_s"] for truth in truths])
    # A variant that centres the lever prior (the pinned-lever runs) centres it on
    # the real-data estimate; here that is the synthetic truth.
    lever_center = {}
    if "prior_lever_center_m" in RUN_VARIANTS[RUN_VARIANT]:
        true_lever = truths[0]["lever"].tolist()
        lever_center = {"prior_lever_center_m": true_lever, "start_lever": true_lever}
    config = nuts_config(
        RUN_VARIANT,
        {
            **lever_center,
            "run_name": run_name(),
            "dogs": list(dogs),
            "esv_table": f"ESV_Tables/{inversion_table}.mat",
            "gps_file": f"synthetic seed {seed}, {run_name()}",
            "CDOG_reference": SITE_ORIGIN_ECEF.tolist(),
            "gps1_to_others": GPS1_TO_OTHERS.tolist(),
            "offsets_s": (np.round(dt_true / OFFSET_ROUND_S) * OFFSET_ROUND_S).tolist(),
            "start_CDOG_aug": prior_aug.tolist(),
            "prior_CDOG_aug_center_m": prior_aug.tolist(),
            "start_esv_bias": [0.0] * len(dogs),
            "seed": int(20261119 + 1000 * seed),
            **OVERRIDES,
        },
    )
    GPS_data, GPS_Coordinates = select_epochs(config, GPS_data, GPS_Coordinates)
    problem = build_problem(
        config,
        GPS_Coordinates,
        GPS_data,
        [survey[0] for survey in surveys],
        *tables_inv,
    )
    if "esv_window_edges_s" in problem:
        config = {**config, "esv_window_edges_s": problem["esv_window_edges_s"]}

    # dc truth per DOG and window: mean of the true dc(t) over that DOG's received
    # pings inside the run's epoch selection.
    edges = np.asarray(problem.get("esv_window_edges_s", [-np.inf, np.inf]))
    true_dc = np.full((len(dogs), len(edges) - 1), np.nan)
    for j, truth in enumerate(truths):
        t = truth["GPS_data_all"][truth["keep"]]
        t, dc = select_epochs(config, t, truth["dc_mps"][truth["keep"]])
        window = np.searchsorted(edges, t, side="right") - 1
        for k in range(len(edges) - 1):
            if np.any(window == k):
                true_dc[j, k] = dc[window == k].mean()
    truth = {
        "seed": seed,
        "track": TRACK,
        "dogs": np.array(dogs),
        "knobs": repr(knobs),
        "CDOG_aug": true_aug,
        "lever": truths[0]["lever"],
        "dt_s": dt_true,
        "drift_rate_s_per_s": truths[0]["drift_rate_s_per_s"],
        "dc_window_mps": true_dc,
        "prior_CDOG_aug_center_m": prior_aug,
    }
    return build_model(config), problem, truth


def seed_paths(seed):
    """Truth file and chain files of one seed."""
    folder = OUTPUT_DIR / f"{run_name()}_nuts"
    return folder / f"seed{seed:04d}_truth.npz", [
        folder / f"seed{seed:04d}_chain{c:02d}.npz" for c in range(N_CHAINS)
    ]


def run_synthetic_chain(seed, chain_index):
    """Run one NUTS chain on the survey of ``seed``; save the truth once."""
    model, problem, truth = synthetic_problem(seed)
    truth_path, chain_paths = seed_paths(seed)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    if not truth_path.exists():
        np.savez(truth_path, **truth)
    return run_chain(chain_index, model, problem, chain_paths[chain_index])


def interval_flags(draws, true_value):
    """Whether the central 68 % and 95 % intervals of ``draws`` hold the truth."""
    lo68, hi68, lo95, hi95 = np.percentile(draws, [16, 84, 2.5, 97.5], axis=0)
    return (
        (lo68 <= true_value) & (true_value <= hi68),
        (lo95 <= true_value) & (true_value <= hi95),
    )


def survey_rows(seed, truth, draws, pair_counts, max_rhat):
    """CSV rows (one per DOG) of one survey.

    ``draws`` holds posterior draws as ``derived_outputs`` arrays (``CDOG_aug`` m,
    ``lever`` m, ``dt`` s, ``esv_bias`` m/s, ``sigma_cm``, ``phi``); ``truth`` is the
    dict of ``synthetic_problem``. Errors are posterior mean minus truth.
    """
    to_enu = enu_rotation()
    lever = draws["lever"]
    _, lever_in95 = interval_flags(lever, truth["lever"])
    rows = []
    for j, dog in enumerate(truth["dogs"]):
        enu = (draws["CDOG_aug"][:, j] - truth["CDOG_aug"][j]) @ to_enu.T * 100
        in68, in95 = interval_flags(enu, 0.0)
        dt_us = (draws["dt"][:, j] - truth["dt_s"][j]) * 1e6
        _, dt_in95 = interval_flags(dt_us, 0.0)
        prior_enu = (
            to_enu @ (truth["prior_CDOG_aug_center_m"][j] - truth["CDOG_aug"][j])
        ) * 100
        row = {
            "seed": seed,
            "DOG": int(dog),
            "max_rhat": max_rhat,
            "n_draws": len(lever),
            "n_pairs": int(pair_counts[j]),
        }
        for a, axis in enumerate("ENU"):
            row[f"{axis}_err_cm"] = enu[:, a].mean()
            row[f"{axis}_sd_cm"] = enu[:, a].std()
            row[f"{axis}_in68"] = int(in68[a])
            row[f"{axis}_in95"] = int(in95[a])
            row[f"{axis}_prior_center_err_cm"] = prior_enu[a]
        for a, axis in enumerate("xyz"):
            row[f"lever_{axis}_err_cm"] = (lever[:, a].mean() - truth["lever"][a]) * 100
            row[f"lever_{axis}_sd_cm"] = lever[:, a].std() * 100
            row[f"lever_{axis}_in95"] = int(lever_in95[a])
        row["dt_err_us"] = dt_us.mean()
        row["dt_sd_us"] = dt_us.std()
        row["dt_in95"] = int(dt_in95)
        dc_err = draws["esv_bias"][:, j].mean(axis=0) - truth["dc_window_mps"][j]
        row["dc_mean_err_mps"] = np.nanmean(dc_err)
        row["dc_window_rms_err_mps"] = np.sqrt(np.nanmean(dc_err**2))
        row["sigma_cm"] = draws["sigma_cm"][:, j].mean()
        row["phi"] = draws["phi"][:, j].mean()
        rows.append(row)
    return rows


def write_summary(rows, path):
    """Write the rows of ``survey_rows`` to ``path`` and print the ENU statistics."""
    if not rows:
        print("no finished seeds")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for axis in "ENU":
        err = np.array([r[f"{axis}_err_cm"] for r in rows])
        sd = np.array([r[f"{axis}_sd_cm"] for r in rows])
        in95 = np.mean([r[f"{axis}_in95"] for r in rows])
        print(
            f"{axis}: rms error {np.sqrt(np.mean(err**2)):.1f} cm, median sd "
            f"{np.median(sd):.1f} cm, 95 % coverage {100 * in95:.0f} %"
        )
    print(f"{len(rows)} rows -> {path}")


def summarize(seeds):
    """Write ``<run>.csv`` from the chains of every finished seed; return the rows."""
    # Imported here so the chain tasks on the cluster do not need arviz.
    import arviz as az

    rows = []
    for seed in seeds:
        truth_path, chain_paths = seed_paths(seed)
        if not truth_path.exists() or not all(p.exists() for p in chain_paths):
            continue
        chains = [load_chain(path) for path in chain_paths]
        if any(int(c["n_done"]) < int(c["n_total"]) for c in chains):
            print(f"seed {seed}: chains unfinished, skipped")
            continue
        n = min(len(c["theta_samples"]) for c in chains)
        theta = np.stack([c["theta_samples"][:n] for c in chains])
        rhat = float(az.rhat(az.convert_to_dataset(theta))["x"].max())
        keys = ("CDOG_aug", "lever", "dt", "esv_bias", "sigma_cm", "phi")
        draws = {key: np.concatenate([c[key] for c in chains]) for key in keys}
        truth = np.load(truth_path)
        rows += survey_rows(seed, truth, draws, chains[0]["pair_counts"], rhat)
    write_summary(rows, OUTPUT_DIR / f"{run_name()}.csv")
    return rows


def laplace_rows(seed):
    """Rows of the survey of ``seed`` from the sampler's Laplace approximation.

    Draws from the Gaussian at the posterior mode stand in for chain samples, so
    the columns match ``summarize`` (``max_rhat`` is nan).
    """
    model, problem, truth = synthetic_problem(seed)
    mode, covariance, _, _ = laplace_approximation(model, problem)
    rng = np.random.default_rng([seed, 4000])
    theta = rng.multivariate_normal(mode, covariance, N_LAPLACE_DRAWS)
    draws = derived_outputs(theta, model, problem)
    return survey_rows(seed, truth, draws, problem["pair_counts"], np.nan)


def summarize_laplace(seeds):
    """Write ``<run>_laplace.csv`` for ``seeds`` on ``N_WORKERS`` cores."""
    with Pool(N_WORKERS) as pool:
        rows = [row for result in pool.imap(laplace_rows, seeds) for row in result]
    write_summary(rows, OUTPUT_DIR / f"{run_name()}_laplace.csv")
    return rows


if __name__ == "__main__":
    # SYN_LAPLACE=1 writes the Laplace summary; SYN_MCMC_SUMMARY=1 the chain
    # summary. Otherwise slurm/realistic_synthetic_mcmc_array.sh runs one chain:
    # array task i is chain i % N_CHAINS of seed FIRST_SEED + i // N_CHAINS.
    if os.environ.get("SYN_LAPLACE") == "1":
        os.environ.setdefault("NUMBA_NUM_THREADS", "1")
        summarize_laplace(range(FIRST_SEED, FIRST_SEED + N_LAPLACE_SURVEYS))
    elif os.environ.get("SYN_MCMC_SUMMARY") == "1":
        summarize(range(FIRST_SEED, FIRST_SEED + N_SURVEYS))
    else:
        task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        run_synthetic_chain(FIRST_SEED + task // N_CHAINS, task % N_CHAINS)
