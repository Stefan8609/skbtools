"""Model of the joint Bermuda inversion (DOGs 1, 3, 4), sampled by MCMC_Numpyro.py.

Holds the run configuration and variants, the fixed-pair problem, the parameter
layout and priors, the NumPy/Numba forward model, likelihood and Laplace
approximation, and the chain-file reader.

Parameter vector ``theta``, in order:

- ``lever`` (3): GPS1-to-transducer lever arm, body frame, m.
- ``CDOG_aug`` (n_dogs, 3): DOG positions, ECEF offsets from ``CDOG_reference``, m.
- ``esv_bias`` (n_dogs, n_splits): ESV bias dc, m/s, per ``np.array_split`` block
  of GPS epochs. With ``esv_model`` "common_windows" it is replaced by
  ``esv_offset`` (n_dogs) plus a zero-mean ``esv_common`` series on fixed GPS-time
  windows shared by all DOGs.
- ``time_bias`` (n_dogs): internal clock correction, s.
- ``drift_rate`` (n_dogs, optional): clock drift, s/s.
- Noise parameters per DOG: ``log_sigma`` (log cm) and, for likelihood "ar1",
  ``phi`` (AR(1) correlation).

With ``robust`` "huber" the AR(1) innovations follow a Huber density instead of a
Gaussian, and sigma is the scale of that density.

Sign convention: ``T_obs = (t_DOG - offset) - t_GPS + time_bias``; outputs report
the clock offset ``dt = offset - time_bias`` (with drift,
``dt(t) = dt0 + drift_rate * (t - t_mid)``).

Arrivals are paired once at the start model and the pairs stay fixed, so the
likelihood is continuous in the parameters. Residuals are cm of range at
``NOMINAL_SOUND_SPEED_MPS``; log-likelihoods omit ``-n/2 log(2 pi)``.
"""

import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import scipy.io as sio

from Inversion_Workflow.Forward_Model.Calculate_Times_Bias import (
    calculateTimesRayTracing_Bias_Real,
    esv_gradient,
    NOMINAL_SOUND_SPEED_MPS,
)
from Inversion_Workflow.Forward_Model.Calculate_Time_Split import (
    calculateTimesRayTracing_heights,
    calculateTimesRayTracing_split,
    calculateTimesRayTracing_windows,
)
from Inversion_Workflow.Forward_Model.Find_ESV import load_esv_table
from Inversion_Workflow.Forward_Model.Find_Transponder import (
    vessel_rotations as find_vessel_rotations,
)
from Inversion_Workflow.Inversion.Numba_xAline import PAIRING_GATE_S, pair_indices
from Inversion_Workflow.Inversion.Numba_xAline_Geiger_bias import (
    HUBER_K,
    compute_Jacobian_biased,
    residual_inliers,
)
from geometry.ECEF_Geodetic import ECEF_Geodetic
from bermuda_data import (
    CDOG_GUESS_AUGMENTS,
    CDOG_REFERENCE,
    GPS1_TO_OTHERS,
    LEG_WINDOWS_H,
    PROJECT_ROOT,
    gps_data_path,
    gps_output_path,
    leg_mask,
)

RANGE_CM_PER_S = NOMINAL_SOUND_SPEED_MPS * 100.0
LIKELIHOOD_MODES = ("iid", "ar1")
ROBUST_MODES = (None, "huber")

# Lever-arm prior, body frame, m from GPS1. Horizontal: the moon-pool center from
# the ship drawings (plotting/Atlantic_Explorer/moon_pool_lever.py), sd 0.5 m for
# the ~1 m opening. Vertical: an unmeasured keel depth of ~14 m, hence sd 2 m.
PRIOR_LEVER_CENTER_M = [-13.1, 9.7, -14.0]
PRIOR_LEVER_SD_M = [0.5, 0.5, 2.0]

# Run definition; JSON-serializable because it is saved with each chain.
CONFIG = {
    "run_name": "bermuda_ar1",
    # "iid" or "ar1".
    "likelihood": "ar1",
    # None: Gaussian innovations. "huber": Huber innovations with tuning constant
    # huber_k (in units of sigma), down-weighting large residuals.
    "robust": None,
    "huber_k": HUBER_K,
    # A gap longer than this starts a new AR(1) segment.
    "ar1_gap_threshold_s": 30.0,
    # Linear clock drift per DOG.
    "clock_drift": False,
    # Epoch selection, applied in this order; None keeps all.
    # [start_s, end_s] GPS-time window.
    "gps_time_window_s": None,
    # [block_s, parity]: alternating GPS-time blocks of this parity.
    "gps_time_blocks": None,
    # [[start_h, end_h], ...]: survey legs (bermuda_data.leg_mask).
    "gps_leg_windows_h": None,
    # Data, paths inside Bermuda_Data; the DOG 1 GPS file serves all DOGs.
    "dogs": [1, 3, 4],
    "esv_table": "ESV_Tables/global_table_esv_extended.mat",
    "gps_file": "GPS_Data/Processed_GPS_Receivers_DOG_1.npz",
    "num_esv_splits": 4,
    "CDOG_reference": CDOG_REFERENCE.tolist(),
    # Receiver grid, body frame, m from GPS1.
    "gps1_to_others": GPS1_TO_OTHERS.tolist(),
    # Clock offsets (s) from the Gauss-Newton offset search of
    # Bermuda_Data_time_bias.py (PRIDE_final GNSS, 17-h window).
    "offsets_s": [1866.016571, 3175.016767, 1939.016699],
    "pair_threshold_s": PAIRING_GATE_S,
    # Drop pairs whose start-model residual exceeds this many MADs (None: keep).
    "outlier_mad_factor": 6.0,
    # Start model for pairing and the mode search (not a prior): per-DOG
    # Gauss-Newton solutions, lever arm averaged over DOGs.
    "start_lever": [-12.927, 9.475, -14.274],
    "start_CDOG_aug": [
        [-397.560, 370.908, 773.555],
        [825.415, -111.242, -734.084],
        [235.272, -1304.841, -2191.259],
    ],
    "start_esv_bias": [-0.1880, -0.1530, -0.1588],
    # Independent Gaussian priors, except a uniform phi.
    "prior_lever_center_m": PRIOR_LEVER_CENTER_M,
    "prior_lever_sd_m": PRIOR_LEVER_SD_M,
    # Centered on the Gauss-Newton starting guesses.
    "prior_CDOG_aug_center_m": [CDOG_GUESS_AUGMENTS[dog].tolist() for dog in (1, 3, 4)],
    "prior_CDOG_aug_sd_m": 5.0,
    "prior_esv_bias_center_m_s": 0.0,
    "prior_esv_bias_sd_m_s": 2.0,
    # time_bias centered on zero, i.e. dt on the alignment offset.
    "prior_dt_sd_s": 0.01,
    "prior_drift_rate_sd": 1e-6,
    "prior_log_sigma_center": float(np.log(20.0)),
    "prior_log_sigma_sd": 1.0,
    "prior_phi_bounds": [-0.999, 0.999],
    # NUTS warm-up iterations and draws per chain; every draw is kept.
    "n_burn": 500,
    "n_samples": 1000,
    "thin": 1,
    # Chains start this many Laplace sds from the mode.
    "overdispersion": 3.0,
    "seed": 20261116,
}

# One dc(t) series shared by all DOGs on fixed GPS-time windows, plus a dc per DOG.
COMMON_WINDOWS = {
    "esv_model": "common_windows",
    "num_esv_splits": 1,
    "esv_window_s": 1800.0,
    "esv_window_min_pairs": 300,
    "esv_window_edges_s": None,
}

RUN_VARIANTS = {
    "iid": {"likelihood": "iid"},
    "ar1": {"likelihood": "ar1"},
    "ar1_drift": {"likelihood": "ar1", "clock_drift": True},
    "ar1_splits1": {"likelihood": "ar1", "num_esv_splits": 1},
    "ar1_splits8": {"likelihood": "ar1", "num_esv_splits": 8},
    "ar1_splits16": {"likelihood": "ar1", "num_esv_splits": 16},
    "ar1_common30": {"likelihood": "ar1", **COMMON_WINDOWS},
    "ar1_common30_drift": {"likelihood": "ar1", **COMMON_WINDOWS, "clock_drift": True},
    "ar1_common60": {"likelihood": "ar1", **COMMON_WINDOWS, "esv_window_s": 3600.0},
    "ar1_common15": {"likelihood": "ar1", **COMMON_WINDOWS, "esv_window_s": 900.0},
    "ar1_common30_huber": {"likelihood": "ar1", **COMMON_WINDOWS, "robust": "huber"},
}
# Repeatability: survey halves split at the median GPS epoch of the DOG 1 file.
HALF_SPLIT_GPS_S = 50423.5
RUN_VARIANTS["ar1_common30_half1"] = {
    **RUN_VARIANTS["ar1_common30"],
    "gps_time_window_s": [0.0, HALF_SPLIT_GPS_S],
}
RUN_VARIANTS["ar1_common30_half2"] = {
    **RUN_VARIANTS["ar1_common30"],
    "gps_time_window_s": [HALF_SPLIT_GPS_S, np.inf],
}
# Lever arm pinned (1 mm sd) at the ar1_common30 posterior mean. This is the 14-h
# window value; update it to the 17-h posterior mean before any *_pinlever run.
FINAL_LEVER_M = [-12.963208, 9.369362, -14.637982]
PINNED_LEVER = {"prior_lever_center_m": FINAL_LEVER_M, "prior_lever_sd_m": [0.001] * 3}
for _half in (1, 2):
    RUN_VARIANTS[f"ar1_common30_half{_half}_pinlever"] = {
        **RUN_VARIANTS[f"ar1_common30_half{_half}"],
        **PINNED_LEVER,
    }
# Geometry-balanced split: alternating 15-min blocks with the same azimuth coverage.
ALT_BLOCK_S = 900.0
for _parity, _name in ((0, "a"), (1, "b")):
    RUN_VARIANTS[f"ar1_common30_alt15{_name}"] = {
        **RUN_VARIANTS["ar1_common30"],
        "gps_time_blocks": [ALT_BLOCK_S, _parity],
    }


def select_dogs(dogs):
    """CONFIG overrides restricting every per-DOG entry to ``dogs``, in that order."""
    index = [CONFIG["dogs"].index(dog) for dog in dogs]
    overrides = {"dogs": list(dogs)}
    for key in (
        "offsets_s",
        "start_CDOG_aug",
        "start_esv_bias",
        "prior_CDOG_aug_center_m",
    ):
        overrides[key] = [CONFIG[key][j] for j in index]
    return overrides


# Both survey legs together. A single straight leg cannot fix a DOG's across-track
# position, so legs are never run alone.
RUN_VARIANTS["ar1_common30_legs"] = {
    **RUN_VARIANTS["ar1_common30"],
    "gps_leg_windows_h": [list(window) for window in LEG_WINDOWS_H],
}

for _dog in (1, 3, 4):
    RUN_VARIANTS[f"ar1_dog{_dog}"] = {"likelihood": "ar1", **select_dogs([_dog])}
    # One DOG with its own dc(t), lever arm free or pinned at the joint value.
    for _suffix in ("", "_legs"):
        RUN_VARIANTS[f"ar1_common30{_suffix}_dog{_dog}"] = {
            **RUN_VARIANTS[f"ar1_common30{_suffix}"],
            **select_dogs([_dog]),
        }
        RUN_VARIANTS[f"ar1_common30{_suffix}_dog{_dog}_pinlever"] = {
            **RUN_VARIANTS[f"ar1_common30{_suffix}_dog{_dog}"],
            **PINNED_LEVER,
        }


def run_config(variant, overrides=None):
    """CONFIG with ``RUN_VARIANTS[variant]`` and ``overrides`` applied.

    ``run_name`` defaults to the variant name; it is the output folder of the run.
    """
    if variant not in RUN_VARIANTS:
        raise ValueError(
            f"Unknown run variant {variant!r}; expected one of {list(RUN_VARIANTS)}"
        )
    return {
        **CONFIG,
        **RUN_VARIANTS[variant],
        "run_name": variant,
        **(overrides or {}),
    }


def time_block_mask(gps_time, block_s, parity):
    """Boolean mask of epochs whose ``block_s``-long GPS-time block has ``parity``."""
    gps_time = np.asarray(gps_time, dtype=float)
    if block_s <= 0 or parity not in (0, 1):
        raise ValueError(f"need block_s > 0 and parity 0 or 1; got {block_s}, {parity}")
    block = np.floor((gps_time - gps_time.min()) / block_s).astype(np.int64)
    return block % 2 == parity


def vessel_rotations(GPS_Coordinates, gps1_to_others):
    """Body-to-ECEF rotations R (N, 3, 3) and displacements d (N, 3), m."""
    return find_vessel_rotations(
        np.asarray(GPS_Coordinates, dtype=float),
        np.asarray(gps1_to_others, dtype=float),
    )


def dog_travel_times(
    DOG_position,
    trans_coords,
    esv_bias_row,
    dz_array,
    angle_array,
    esv_matrix,
    epoch_window=None,
):
    """Modelled travel times (s) from one DOG to every transducer epoch.

    ``esv_bias_row`` holds dc per split, or per window when ``epoch_window`` (the
    window index of each epoch) is given.
    """
    if epoch_window is not None:
        times, _ = calculateTimesRayTracing_windows(
            DOG_position,
            trans_coords,
            esv_bias_row,
            epoch_window,
            dz_array,
            angle_array,
            esv_matrix,
        )
        return times
    if esv_bias_row.shape[0] > 1:
        times, _ = calculateTimesRayTracing_split(
            DOG_position, trans_coords, esv_bias_row, dz_array, angle_array, esv_matrix
        )
    else:
        times, _ = calculateTimesRayTracing_Bias_Real(
            DOG_position,
            trans_coords,
            esv_bias_row[0],
            dz_array,
            angle_array,
            esv_matrix,
        )
    return times


def split_index(epochs, n_epochs, num_splits):
    """``np.array_split`` block of each epoch index out of ``n_epochs``."""
    sizes = [len(block) for block in np.array_split(np.arange(n_epochs), num_splits)]
    starts = np.cumsum([0] + sizes[:-1])
    return np.searchsorted(starts, epochs, side="right") - 1


def window_index(times, edges):
    """Window index of each time for GPS-time ``edges`` (s), clipped to the ends."""
    edges = np.asarray(edges, dtype=float)
    inside = np.searchsorted(edges, times, side="right") - 1
    return np.clip(inside, 0, edges.size - 2).astype(np.int64)


def common_window_edges(pair_gps_time, window_s, min_pairs):
    """GPS-time edges (s) of ``window_s`` windows over the pairs, and merge count.

    Windows with fewer than ``min_pairs`` pairs are merged into a neighbour.
    """
    if window_s <= 0:
        raise ValueError(f"esv_window_s must be positive; got {window_s}")
    start, end = float(np.min(pair_gps_time)), float(np.max(pair_gps_time))
    n_windows = max(1, int(np.ceil((end - start) / window_s)))
    edges = list(start + window_s * np.arange(n_windows))
    edges.append(end)
    n_merged = 0
    while len(edges) > 2:
        counts = np.bincount(
            window_index(pair_gps_time, edges), minlength=len(edges) - 1
        )
        sparse = np.flatnonzero(counts < min_pairs)
        if sparse.size == 0:
            break
        k = int(sparse[0])
        del edges[1 if k == 0 else k]
        n_merged += 1
    return edges, n_merged


def load_bermuda_inputs(config):
    """ESV table, GPS epochs, DOG arrivals and input-file hashes of ``config``."""
    paths = {
        "esv_table": gps_data_path(config["esv_table"]),
        "gps_file": gps_data_path(config["gps_file"]),
    }
    for dog in config["dogs"]:
        paths[f"DOG{dog}"] = gps_data_path(f"CDOG_Data/DOG{dog}-camp.mat")

    dz_array, angle_array, esv_matrix = load_esv_table(paths["esv_table"])
    gps = np.load(paths["gps_file"])
    CDOG_all_data = []
    for dog in config["dogs"]:
        tags = sio.loadmat(paths[f"DOG{dog}"])["tags"].astype(float)
        tags[:, 1] /= 1e9  # fractional part is stored in nanoseconds
        CDOG_all_data.append(tags)

    file_hashes = {}
    for name, path in paths.items():
        file_hashes[name] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(path),
        }
    return {
        "GPS_Coordinates": gps["GPS_Coordinates"],
        "GPS_data": gps["GPS_data"],
        "CDOG_all_data": CDOG_all_data,
        "dz_array": np.ascontiguousarray(dz_array),
        "angle_array": np.ascontiguousarray(angle_array),
        "esv_matrix": np.ascontiguousarray(esv_matrix),
        "input_files": file_hashes,
    }


def _sha256(path):
    """SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_problem(
    config,
    GPS_Coordinates,
    GPS_data,
    CDOG_all_data,
    dz_array,
    angle_array,
    esv_matrix,
    input_files=None,
):
    """Pair arrivals at the start model and return the fixed-pair problem dict.

    GPS_Coordinates is (N, 4, 3) ECEF m, GPS_data (N,) GPS s, and each
    CDOG_all_data[j] (M_j, 2) integer and fractional DOG-clock s.
    """
    num_dogs = len(config["dogs"])
    num_splits = config["num_esv_splits"]
    GPS_Coordinates = np.asarray(GPS_Coordinates, dtype=float)
    GPS_data = np.asarray(GPS_data, dtype=float)
    n_epochs = GPS_data.shape[0]
    if GPS_Coordinates.shape != (n_epochs, 4, 3):
        raise ValueError(
            f"GPS_Coordinates must be ({n_epochs}, 4, 3); got {GPS_Coordinates.shape}"
        )
    if len(CDOG_all_data) != num_dogs or len(config["offsets_s"]) != num_dogs:
        raise ValueError(
            f"Expected {num_dogs} DOG arrays and offsets for dogs {config['dogs']}; "
            f"got {len(CDOG_all_data)} and {len(config['offsets_s'])}"
        )
    for j, tags in enumerate(CDOG_all_data):
        if tags.ndim != 2 or tags.shape[1] != 2:
            raise ValueError(f"CDOG data {j} must be (M, 2); got {tags.shape}")

    R, d = vessel_rotations(GPS_Coordinates, config["gps1_to_others"])
    CDOG_reference = np.array(config["CDOG_reference"], dtype=float)
    offsets = np.array(config["offsets_s"], dtype=float)
    start_trans = R @ np.array(config["start_lever"], dtype=float) + d
    start_aug = np.array(config["start_CDOG_aug"], dtype=float)

    gps_pair_indices = np.zeros((num_dogs, n_epochs), dtype=np.int64)
    pair_time_base_2d = np.zeros((num_dogs, n_epochs))
    pair_counts = np.zeros(num_dogs, dtype=np.int64)
    dropped_pairs = []
    for j in range(num_dogs):
        tags = np.ascontiguousarray(CDOG_all_data[j], dtype=float)
        esv_start = np.full(num_splits, float(config["start_esv_bias"][j]))
        times = dog_travel_times(
            CDOG_reference + start_aug[j],
            start_trans,
            esv_start,
            dz_array,
            angle_array,
            esv_matrix,
        )
        cdog_idx, gps_idx = pair_indices(
            offsets[j], config["pair_threshold_s"], tags, GPS_data, times
        )
        base = tags[cdog_idx, 0] + tags[cdog_idx, 1] - offsets[j] - GPS_data[gps_idx]

        if config["outlier_mad_factor"] is not None:
            start_residual_cm = (base - times[gps_idx]) * RANGE_CM_PER_S
            keep = residual_inliers(
                start_residual_cm, float(config["outlier_mad_factor"])
            )
            for k in np.flatnonzero(~keep):
                dropped_pairs.append(
                    {
                        "dog": config["dogs"][j],
                        "cdog_index": int(cdog_idx[k]),
                        "gps_index": int(gps_idx[k]),
                        "gps_time_s": float(GPS_data[gps_idx[k]]),
                        "start_residual_cm": float(start_residual_cm[k]),
                    }
                )
            cdog_idx, gps_idx, base = cdog_idx[keep], gps_idx[keep], base[keep]

        pair_counts[j] = gps_idx.shape[0]
        gps_pair_indices[j, : pair_counts[j]] = gps_idx
        pair_time_base_2d[j, : pair_counts[j]] = base

    pair_dog = np.repeat(np.arange(num_dogs), pair_counts)
    pair_gps_index = np.concatenate(
        [gps_pair_indices[j, : pair_counts[j]] for j in range(num_dogs)]
    )
    pair_time_base = np.concatenate(
        [pair_time_base_2d[j, : pair_counts[j]] for j in range(num_dogs)]
    )
    pair_gps_time = GPS_data[pair_gps_index]
    bounds = np.concatenate([[0], np.cumsum(pair_counts)])
    pair_slices = [slice(bounds[j], bounds[j + 1]) for j in range(num_dogs)]

    t_mid = np.empty(num_dogs)
    segment_start = np.zeros(pair_dog.shape[0], dtype=bool)
    for j, sel in enumerate(pair_slices):
        if pair_counts[j] < 2:
            raise ValueError(f"DOG {config['dogs'][j]} has {pair_counts[j]} pairs")
        times_j = pair_gps_time[sel]
        lag = np.diff(times_j)
        if np.any(lag <= 0):
            raise ValueError(
                f"Paired GPS times of DOG {config['dogs'][j]} not increasing"
            )
        t_mid[j] = 0.5 * (times_j[0] + times_j[-1])
        starts = np.concatenate([[True], lag > config["ar1_gap_threshold_s"]])
        segment_start[sel] = starts

    windows = {}
    if config.get("esv_model", "splits") == "common_windows":
        edges = config["esv_window_edges_s"]
        if edges is None:
            edges, n_merged = common_window_edges(
                pair_gps_time,
                float(config["esv_window_s"]),
                int(config["esv_window_min_pairs"]),
            )
            print(f"dc windows: {len(edges) - 1}, {n_merged} merged", flush=True)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("esv_window_edges_s must be increasing")
        pair_window = window_index(pair_gps_time, edges)
        counts = np.bincount(pair_window, minlength=len(edges) - 1)
        if np.any(counts == 0):
            raise ValueError(
                f"dc windows {np.flatnonzero(counts == 0).tolist()} hold no pairs; "
                "a window without data would rest on the prior alone"
            )
        windows = {
            "esv_window_edges_s": [float(edge) for edge in edges],
            "epoch_window": window_index(GPS_data, edges),
            "pair_window": pair_window,
        }

    print(
        "Fixed pairs per DOG:",
        pair_counts.tolist(),
        "| dropped outliers:",
        len(dropped_pairs),
        "| AR(1) segments:",
        int(segment_start.sum()),
        flush=True,
    )
    return {
        "R_stacked": np.ascontiguousarray(R.reshape(n_epochs * 3, 3)),
        "d": d,
        "CDOG_reference": CDOG_reference,
        "offsets": offsets,
        "dz_array": dz_array,
        "angle_array": angle_array,
        "esv_matrix": esv_matrix,
        "n_epochs": n_epochs,
        "gps_pair_indices": gps_pair_indices,
        "pair_time_base_2d": pair_time_base_2d,
        "pair_counts": pair_counts,
        "pair_dog": pair_dog,
        "pair_gps_index": pair_gps_index,
        "pair_time_base": pair_time_base,
        "pair_t_from_mid": pair_gps_time - t_mid[pair_dog],
        "pair_slices": pair_slices,
        "segment_start": segment_start,
        "t_mid": t_mid,
        "dropped_pairs": dropped_pairs,
        "input_files": input_files or {},
        **windows,
    }


def num_esv_windows(config):
    """Number of dc windows of a "common_windows" configuration."""
    edges = config["esv_window_edges_s"]
    if edges is None:
        raise ValueError(
            "esv_window_edges_s is not set: build the problem first (setup_bermuda "
            "stores the edges in the configuration)"
        )
    return len(edges) - 1


def common_series_matrix(n_windows):
    """(n_windows, n_windows - 1) map from esv_common to the zero-mean series."""
    return np.vstack([np.eye(n_windows - 1), -np.ones((1, n_windows - 1))])


def parameter_layout(config):
    """Slices of each parameter block in theta, and a name for every entry."""
    dogs = config["dogs"]
    blocks = [
        ("lever", [f"lever_{axis}" for axis in "xyz"]),
        ("CDOG_aug", [f"CDOG_aug_DOG{dog}_{axis}" for dog in dogs for axis in "xyz"]),
    ]
    if config.get("esv_model", "splits") == "common_windows":
        blocks += [
            ("esv_offset", [f"esv_offset_DOG{dog}" for dog in dogs]),
            (
                "esv_common",
                [f"esv_common_w{k}" for k in range(num_esv_windows(config) - 1)],
            ),
        ]
    else:
        blocks.append(
            (
                "esv_bias",
                [
                    f"esv_bias_DOG{dog}_split{s}"
                    for dog in dogs
                    for s in range(config["num_esv_splits"])
                ],
            )
        )
    blocks.append(("time_bias", [f"time_bias_internal_DOG{dog}" for dog in dogs]))
    if config["clock_drift"]:
        blocks.append(("drift_rate", [f"drift_rate_DOG{dog}" for dog in dogs]))
    blocks.append(("log_sigma", [f"log_sigma_cm_DOG{dog}" for dog in dogs]))
    if config["likelihood"] == "ar1":
        blocks.append(("phi", [f"phi_DOG{dog}" for dog in dogs]))

    layout = {}
    names = []
    for block, entries in blocks:
        layout[block] = slice(len(names), len(names) + len(entries))
        names += entries
    return layout, names


def build_model(config):
    """Parameter layout, priors and start vector."""
    if config["likelihood"] not in LIKELIHOOD_MODES:
        raise ValueError(
            f"likelihood must be one of {LIKELIHOOD_MODES}; "
            f"got {config['likelihood']!r}"
        )
    robust = config.get("robust")
    if robust not in ROBUST_MODES:
        raise ValueError(f"robust must be one of {ROBUST_MODES}; got {robust!r}")
    if robust == "huber" and not config["huber_k"] > 0:
        raise ValueError(f"huber_k must be positive; got {config['huber_k']!r}")
    common_windows = config.get("esv_model", "splits") == "common_windows"
    if config.get("esv_model", "splits") not in ("splits", "common_windows"):
        raise ValueError(
            f"esv_model must be 'splits' or 'common_windows'; "
            f"got {config['esv_model']!r}"
        )
    if common_windows and config["num_esv_splits"] != 1:
        raise ValueError(
            f"common_windows needs num_esv_splits = 1; got {config['num_esv_splits']}"
        )

    num_dogs = len(config["dogs"])
    num_splits = num_esv_windows(config) if common_windows else config["num_esv_splits"]
    layout, names = parameter_layout(config)
    n_params = len(names)

    center = np.full(n_params, np.nan)
    sd = np.full(n_params, np.nan)
    center[layout["lever"]] = config["prior_lever_center_m"]
    sd[layout["lever"]] = config["prior_lever_sd_m"]
    center[layout["CDOG_aug"]] = np.ravel(config["prior_CDOG_aug_center_m"])
    sd[layout["CDOG_aug"]] = config["prior_CDOG_aug_sd_m"]
    if common_windows:
        center[layout["esv_offset"]] = config["prior_esv_bias_center_m_s"]
        sd[layout["esv_offset"]] = config["prior_esv_bias_sd_m_s"]
        center[layout["esv_common"]] = 0.0
        sd[layout["esv_common"]] = config["prior_esv_bias_sd_m_s"]
    else:
        center[layout["esv_bias"]] = config["prior_esv_bias_center_m_s"]
        sd[layout["esv_bias"]] = config["prior_esv_bias_sd_m_s"]
    center[layout["time_bias"]] = 0.0
    sd[layout["time_bias"]] = config["prior_dt_sd_s"]
    if "drift_rate" in layout:
        center[layout["drift_rate"]] = 0.0
        sd[layout["drift_rate"]] = config["prior_drift_rate_sd"]
    center[layout["log_sigma"]] = config["prior_log_sigma_center"]
    sd[layout["log_sigma"]] = config["prior_log_sigma_sd"]
    if not np.all(sd[np.isfinite(sd)] > 0):
        raise ValueError("Prior sds must be positive")

    start = np.zeros(n_params)
    start[layout["lever"]] = config["start_lever"]
    start[layout["CDOG_aug"]] = np.ravel(config["start_CDOG_aug"])
    if common_windows:
        start[layout["esv_offset"]] = config["start_esv_bias"]
    else:
        start[layout["esv_bias"]] = np.repeat(config["start_esv_bias"], num_splits)
    start[layout["log_sigma"]] = config["prior_log_sigma_center"]

    geometric_end = layout["time_bias"].stop
    if "drift_rate" in layout:
        geometric_end = layout["drift_rate"].stop

    return {
        "config": config,
        "num_dogs": num_dogs,
        "num_splits": num_splits,
        "layout": layout,
        "names": names,
        "prior_center": center,
        "prior_sd": sd,
        "gaussian": np.isfinite(sd),
        "start_theta": start,
        "geometric_end": geometric_end,
    }


def esv_bias_matrix(theta, model):
    """dc (m/s), (..., n_dogs, num_splits), from theta (..., n_params)."""
    layout = model["layout"]
    shape = theta.shape[:-1] + (model["num_dogs"], model["num_splits"])
    if "esv_bias" in layout:
        return theta[..., layout["esv_bias"]].reshape(shape)
    common = (
        theta[..., layout["esv_common"]] @ common_series_matrix(model["num_splits"]).T
    )
    return theta[..., layout["esv_offset"], None] + common[..., None, :]


def unpack(theta, model):
    """Split theta into named arrays; absent blocks are returned as zeros."""
    layout = model["layout"]
    num_dogs = model["num_dogs"]
    params = {
        "lever": theta[layout["lever"]],
        "CDOG_aug": theta[layout["CDOG_aug"]].reshape(num_dogs, 3),
        "esv_bias": esv_bias_matrix(theta, model),
        "time_bias": theta[layout["time_bias"]],
    }
    for block in ("drift_rate", "log_sigma", "phi"):
        params[block] = theta[layout[block]] if block in layout else np.zeros(num_dogs)
    return params


def residuals_cm(theta, model, problem):
    """Range residuals (cm), observed minus modelled, for all pairs in DOG order."""
    epoch_window = problem.get("epoch_window")
    if ("esv_offset" in model["layout"]) != (epoch_window is not None):
        raise ValueError("Model and problem disagree on the esv_model")
    params = unpack(theta, model)
    trans = (problem["R_stacked"] @ params["lever"]).reshape(-1, 3) + problem["d"]
    # Each pair takes the dc block of its epoch; heights are shared by all DOGs.
    pair_gps_index = problem["pair_gps_index"]
    if epoch_window is not None:
        pair_block = problem["pair_window"]
    elif model["num_splits"] > 1:
        pair_block = split_index(
            pair_gps_index, problem["n_epochs"], model["num_splits"]
        )
    else:
        pair_block = None
    if pair_block is not None:
        heights = ECEF_Geodetic(trans)[2]
    residuals = np.empty(problem["pair_dog"].shape[0])
    for j, sel in enumerate(problem["pair_slices"]):
        DOG_position = problem["CDOG_reference"] + params["CDOG_aug"][j]
        epochs = pair_gps_index[sel]
        if pair_block is None:
            times, _ = calculateTimesRayTracing_Bias_Real(
                DOG_position,
                trans[epochs],
                params["esv_bias"][j, 0],
                problem["dz_array"],
                problem["angle_array"],
                problem["esv_matrix"],
            )
        else:
            times, _ = calculateTimesRayTracing_heights(
                DOG_position,
                trans[epochs],
                heights[epochs],
                params["esv_bias"][j],
                pair_block[sel],
                problem["dz_array"],
                problem["angle_array"],
                problem["esv_matrix"],
            )
        residuals[sel] = (
            problem["pair_time_base"][sel]
            + params["time_bias"][j]
            - params["drift_rate"][j] * problem["pair_t_from_mid"][sel]
            - times
        ) * RANGE_CM_PER_S
    return residuals


def whiten_ar1(x, segment_start, pair_dog, sigma_cm, phi):
    """Unit-variance AR(1) innovations of x (n,) or (n, k) and their sds (cm).

    x is time-ordered within each DOG; each segment restarts the process.
    """
    rho = np.where(segment_start, 0.0, phi[pair_dog])
    innovation_sd = sigma_cm[pair_dog] * np.sqrt(1.0 - rho * rho)
    previous = np.zeros_like(x)
    previous[1:] = x[:-1]
    if x.ndim == 2:
        return (x - rho[:, None] * previous) / innovation_sd[:, None], innovation_sd
    return (x - rho * previous) / innovation_sd, innovation_sd


def ar1_log_likelihood(residuals, segment_start, pair_dog, sigma_cm, phi):
    """Gaussian AR(1) log-likelihood per DOG; phi = 0 gives the iid likelihood."""
    whitened, innovation_sd = whiten_ar1(
        residuals, segment_start, pair_dog, sigma_cm, phi
    )
    return -0.5 * np.dot(whitened, whitened) - np.sum(np.log(innovation_sd))


def huber_rho(z, huber_k):
    """Huber loss of standardized residuals z: z^2/2 inside huber_k, linear beyond."""
    size = np.abs(z)
    return np.where(size <= huber_k, 0.5 * z * z, huber_k * size - 0.5 * huber_k**2)


def huber_log_likelihood(whitened, innovation_sd, huber_k):
    """Huber log-likelihood of unit-scale innovations, omitting -n/2 log(2 pi).

    The density is exp(-huber_rho(z)) / C with C = sqrt(2 pi) (2 Phi(k) - 1)
    + 2 exp(-k^2 / 2) / k, so its values compare with the Gaussian ones.
    """
    k = huber_k
    normalizer = (
        math.sqrt(2 * math.pi) * math.erf(k / math.sqrt(2))
        + 2 * math.exp(-0.5 * k * k) / k
    )
    log_c = math.log(normalizer) - 0.5 * math.log(2 * math.pi)
    return (
        -np.sum(huber_rho(whitened, k))
        - whitened.shape[0] * log_c
        - np.sum(np.log(innovation_sd))
    )


def noise_parameters(theta, model):
    """Residual sd (cm) and phi per DOG at theta; phi is zero for "iid"."""
    params = unpack(theta, model)
    return np.exp(params["log_sigma"]), params["phi"]


def log_prior(theta, model):
    """Log prior density up to a constant; -inf when phi is out of bounds."""
    layout = model["layout"]
    if "phi" in layout:
        low, high = model["config"]["prior_phi_bounds"]
        phi = theta[layout["phi"]]
        if np.any(phi <= low) or np.any(phi >= high):
            return -np.inf
    g = model["gaussian"]
    z = (theta[g] - model["prior_center"][g]) / model["prior_sd"][g]
    return -0.5 * np.dot(z, z)


def log_likelihood(theta, model, problem):
    """AR(1) log-likelihood (Gaussian or Huber), up to the constant -n/2 log(2 pi)."""
    sigma, phi = noise_parameters(theta, model)
    residuals = residuals_cm(theta, model, problem)
    if model["config"].get("robust") == "huber":
        whitened, innovation_sd = whiten_ar1(
            residuals, problem["segment_start"], problem["pair_dog"], sigma, phi
        )
        return huber_log_likelihood(
            whitened, innovation_sd, float(model["config"]["huber_k"])
        )
    return ar1_log_likelihood(
        residuals, problem["segment_start"], problem["pair_dog"], sigma, phi
    )


def log_posterior(theta, model, problem):
    """Return (log posterior, log-likelihood); both -inf outside the support."""
    lp = log_prior(theta, model)
    if not np.isfinite(lp):
        return -np.inf, -np.inf
    ll = log_likelihood(theta, model, problem)
    if not np.isfinite(ll):
        return -np.inf, -np.inf
    return lp + ll, ll


def residual_noise_estimates(residuals, problem):
    """Per-DOG RMS (cm) and lag-one autocorrelation within AR(1) segments."""
    num_dogs = len(problem["pair_slices"])
    sigma = np.empty(num_dogs)
    phi = np.empty(num_dogs)
    follows = ~problem["segment_start"]
    for j, sel in enumerate(problem["pair_slices"]):
        r = residuals[sel]
        later = np.flatnonzero(follows[sel])
        sigma[j] = np.sqrt(np.mean(r * r))
        phi[j] = np.sum(r[later] * r[later - 1]) / np.sum(r[later - 1] ** 2)
    return sigma, phi


def residual_jacobian(theta, model, problem):
    """Analytic Jacobian (n_pairs, n_geometric) of residuals_cm, cm per unit.

    With r = (T_obs + time_bias - drift_rate * (t - t_mid) - T) * RANGE_CM_PER_S and
    T = |x - s| / (c0 + dc): dT/dx and dT/ddc from ``compute_Jacobian_biased``
    (including the ESV-table gradient of c0), dT/ds = -(x - s) / (|x - s| c) -
    (T / c) grad_s c0, and ds/dlever = R for each epoch's body-to-ECEF rotation.
    """
    layout = model["layout"]
    params = unpack(theta, model)
    n_pairs = problem["pair_dog"].shape[0]
    pair_gps_index = problem["pair_gps_index"]
    rotations = problem["R_stacked"].reshape(-1, 3, 3)
    trans = rotations @ params["lever"] + problem["d"]
    if problem.get("epoch_window") is not None:
        pair_block = problem["pair_window"]
    else:
        pair_block = split_index(
            pair_gps_index, problem["n_epochs"], model["num_splits"]
        )

    jacobian = np.zeros((n_pairs, model["geometric_end"]))
    for j, sel in enumerate(problem["pair_slices"]):
        DOG_position = problem["CDOG_reference"] + params["CDOG_aug"][j]
        epochs = pair_gps_index[sel]
        transducers = trans[epochs]
        times, esv = calculateTimesRayTracing_heights(
            DOG_position,
            transducers,
            ECEF_Geodetic(transducers)[2],
            params["esv_bias"][j],
            pair_block[sel],
            problem["dz_array"],
            problem["angle_array"],
            problem["esv_matrix"],
        )
        grad_x, grad_s = esv_gradient(
            DOG_position,
            transducers,
            problem["dz_array"],
            problem["angle_array"],
            problem["esv_matrix"],
            True,
        )
        J = compute_Jacobian_biased(DOG_position, transducers, times, esv, grad_x)
        dT_ds = (transducers - DOG_position) / (times * esv * esv)[:, None]
        dT_ds -= (times / esv)[:, None] * grad_s
        rows = np.arange(sel.start, sel.stop)
        block = pair_block[sel]

        jacobian[sel, layout["lever"]] = -np.einsum(
            "na,nab->nb", dT_ds, rotations[epochs]
        )
        dog_start = layout["CDOG_aug"].start + 3 * j
        jacobian[sel, dog_start : dog_start + 3] = -J[:, :3]
        dr_ddc = -J[:, 4]
        if "esv_bias" in layout:
            columns = layout["esv_bias"].start + j * model["num_splits"] + block
            jacobian[rows, columns] = dr_ddc
        else:
            jacobian[sel, layout["esv_offset"].start + j] = dr_ddc
            series = common_series_matrix(model["num_splits"])[block]
            jacobian[sel, layout["esv_common"]] = dr_ddc[:, None] * series
        jacobian[sel, layout["time_bias"].start + j] = 1.0
        if "drift_rate" in layout:
            drift_column = layout["drift_rate"].start + j
            jacobian[sel, drift_column] = -problem["pair_t_from_mid"][sel]
    return jacobian * RANGE_CM_PER_S


def laplace_approximation(model, problem, max_iterations=8):
    """Gauss-Newton mode and Gaussian covariance of the posterior.

    With ``robust`` "huber" the mode search is iteratively reweighted (Huber
    weights on the whitened residuals) and the Hessian carries those weights.
    Returns ``(theta, cov, sigma_cm, phi)``.
    """
    config = model["config"]
    huber_k = float(config["huber_k"]) if config.get("robust") == "huber" else None
    geo = slice(0, model["geometric_end"])
    precision = 1.0 / model["prior_sd"][geo] ** 2
    center = model["prior_center"][geo]
    low, high = config["prior_phi_bounds"]
    theta = model["start_theta"].copy()

    def noise_for_whitening(residuals):
        """Sigma (cm) and phi per DOG estimated from the residuals."""
        sigma, phi = residual_noise_estimates(residuals, problem)
        if config["likelihood"] != "ar1":
            phi = np.zeros(model["num_dogs"])
        return sigma, np.clip(phi, low + 1e-6, high - 1e-6)

    def whiten(x, noise):
        """AR(1)-whitened x (n,) or (n, k) for the noise estimates."""
        whitened, _ = whiten_ar1(
            x, problem["segment_start"], problem["pair_dog"], *noise
        )
        return whitened

    def objective(theta_trial, noise):
        """Negative log posterior of the geometric block, up to a constant."""
        w = whiten(residuals_cm(theta_trial, model, problem), noise)
        z = theta_trial[geo] - center
        if huber_k is not None:
            return np.sum(huber_rho(w, huber_k)) + 0.5 * np.dot(precision * z, z)
        return 0.5 * np.dot(w, w) + 0.5 * np.dot(precision * z, z)

    def whitened_system(theta_point):
        """Gauss-Newton Hessian, gradient and noise estimates at theta_point."""
        residuals = residuals_cm(theta_point, model, problem)
        noise = noise_for_whitening(residuals)
        jacobian = residual_jacobian(theta_point, model, problem)
        w = whiten(residuals, noise)
        J_w = whiten(jacobian, noise)
        if huber_k is not None:
            weights = np.minimum(1.0, huber_k / np.maximum(np.abs(w), 1e-300))
            J_w = J_w * np.sqrt(weights)[:, None]
            w = w * weights / np.sqrt(weights)
        hessian = J_w.T @ J_w + np.diag(precision)
        gradient = J_w.T @ w + precision * (theta_point[geo] - center)
        return hessian, gradient, noise

    for iteration in range(max_iterations):
        hessian, gradient, noise = whitened_system(theta)
        step = -np.linalg.solve(hessian, gradient)
        current = objective(theta, noise)
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = theta.copy()
            trial[geo] += fraction * step
            if objective(trial, noise) < current:
                theta = trial
                accepted = True
                break
        newton_decrement = np.sqrt(abs(step @ hessian @ step))
        print(
            f"Mode search iteration {iteration}: objective {current:.2f}, "
            f"Newton decrement {newton_decrement:.3g}",
            flush=True,
        )
        if not accepted or newton_decrement < 1e-3:
            break

    hessian, _, (sigma, phi) = whitened_system(theta)
    n_params = theta.shape[0]
    cov = np.zeros((n_params, n_params))
    # Invert in unit-diagonal form: the raw Hessian can be too ill-conditioned.
    scale = 1.0 / np.sqrt(np.diag(hessian))
    cov[geo, geo] = scale[:, None] * np.linalg.inv(hessian * np.outer(scale, scale))
    cov[geo, geo] *= scale[None, :]
    pair_counts = problem["pair_counts"].astype(float)
    layout = model["layout"]
    theta[layout["log_sigma"]] = np.log(sigma)
    n_effective = pair_counts * (1.0 - phi) / (1.0 + phi)
    cov[layout["log_sigma"], layout["log_sigma"]] = np.diag(1.0 / (2 * n_effective))
    if "phi" in layout:
        theta[layout["phi"]] = phi
        cov[layout["phi"], layout["phi"]] = np.diag((1.0 - phi**2) / pair_counts)
    return theta, cov, sigma, phi


def git_revision():
    """Commit hash of the repository and whether tracked files are modified."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return commit, bool(status)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def derived_outputs(theta_samples, model, problem):
    """Named arrays of theta_samples (n, n_params); dt = offset - time_bias."""
    n = theta_samples.shape[0]
    layout = model["layout"]
    num_dogs = model["num_dogs"]
    out = {
        "lever": theta_samples[:, layout["lever"]],
        "CDOG_aug": theta_samples[:, layout["CDOG_aug"]].reshape(n, num_dogs, 3),
        "esv_bias": esv_bias_matrix(theta_samples, model),
        "dt": problem["offsets"] - theta_samples[:, layout["time_bias"]],
        "drift_rate": (
            theta_samples[:, layout["drift_rate"]]
            if "drift_rate" in layout
            else np.zeros((n, num_dogs))
        ),
    }
    sigma = np.empty((n, num_dogs))
    phi = np.empty((n, num_dogs))
    for i in range(n):
        sigma[i], phi[i] = noise_parameters(theta_samples[i], model)
    out["sigma_cm"] = sigma
    out["phi"] = phi
    if "esv_common" in layout:
        out["esv_common"] = theta_samples[:, layout["esv_common"]] @ (
            common_series_matrix(model["num_splits"]).T
        )
    return out


def load_chain(path):
    """Arrays of a chain file plus the derived_outputs arrays, as a dict."""
    with np.load(path) as saved:
        chain = {key: saved[key] for key in saved.files}
    if "lever" not in chain:
        model = build_model(json.loads(str(chain["config_json"])))
        problem = {"offsets": chain["offsets_s"]}
        chain.update(derived_outputs(chain["theta_samples"], model, problem))
    return chain


def select_epochs(config, GPS_data, GPS_Coordinates):
    """``(GPS_data, GPS_Coordinates)`` of the epochs selected by ``config``."""
    keep = np.ones(len(GPS_data), dtype=bool)
    window = config.get("gps_time_window_s")
    if window is not None:
        if len(window) != 2 or not window[0] < window[1]:
            raise ValueError(f"gps_time_window_s must be [start, end]; got {window}")
        keep &= (GPS_data >= window[0]) & (GPS_data < window[1])
    blocks = config.get("gps_time_blocks")
    if blocks is not None:
        in_blocks = time_block_mask(GPS_data[keep], blocks[0], int(blocks[1]))
        keep[np.flatnonzero(keep)[~in_blocks]] = False
    legs = config.get("gps_leg_windows_h")
    if legs is not None:
        if any(len(leg) != 2 or not leg[0] < leg[1] for leg in legs):
            raise ValueError(
                f"gps_leg_windows_h must be [[start_h, end_h], ...]; got {legs}"
            )
        keep &= leg_mask(GPS_data, legs)
    if not keep.any():
        raise ValueError("no GPS epochs left after the time selection of the run")
    return GPS_data[keep], GPS_Coordinates[keep]


def setup_bermuda(config):
    """Load the Bermuda data; return ``(model, problem)``."""
    inputs = load_bermuda_inputs(config)
    GPS_data, GPS_Coordinates = select_epochs(
        config, inputs["GPS_data"], inputs["GPS_Coordinates"]
    )
    problem = build_problem(
        config,
        GPS_Coordinates,
        GPS_data,
        inputs["CDOG_all_data"],
        inputs["dz_array"],
        inputs["angle_array"],
        inputs["esv_matrix"],
        input_files=inputs["input_files"],
    )
    if "esv_window_edges_s" in problem:
        config = {**config, "esv_window_edges_s": problem["esv_window_edges_s"]}
    return build_model(config), problem


def chain_output_path(config, chain_index):
    """``Output/MCMC_Chains/<run_name>/chain_<NN>.npz``."""
    return gps_output_path(
        "MCMC_Chains", config["run_name"], f"chain_{chain_index:02d}.npz"
    )


def warm_up_numba(config):
    """Compile and cache the Numba kernels once, before parallel chains start."""
    for esv_model in ({"esv_model": "splits"}, COMMON_WINDOWS):
        model, problem = setup_bermuda(
            {**config, "likelihood": "ar1", "clock_drift": True, **esv_model}
        )
        log_posterior(model["start_theta"], model, problem)
        residual_jacobian(model["start_theta"], model, problem)
    print("Numba kernels compiled", flush=True)
