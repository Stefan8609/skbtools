import numpy as np
import pytest

from Inversion_Workflow.MCMC_Functions import MCMC_sampler as ms
from plotting.Atlantic_Explorer.moon_pool_lever import moon_pool_center_body_frame


def synthetic_problem(num_esv_splits=1, n_arrivals=60):
    """One DOG 5 km below a vessel circling at 1 km radius, constant 1500 m/s ESV.

    Sixty 1 s epochs with a 100 s gap after epoch 40 (an AR(1) segment break) and
    3 cm of range noise; the DOG records the first n_arrivals of them. Returns
    the configuration and the built problem.
    """
    CDOG_reference = np.array(ms.CONFIG["CDOG_reference"])
    up = CDOG_reference / np.linalg.norm(CDOG_reference)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    # A fixed receiver grid (the pre-2026-11-21 Bermuda grid), so the problem does
    # not change when the site grid is refitted.
    grid = np.array(
        [
            [0.0, 0.0, 0.0],
            [-2.39341409, -4.22350344, 0.02941493],
            [-12.09568416, -0.94568462, 0.0043972],
            [-8.68674054, 5.16918806, 0.02499322],
        ]
    )
    lever = np.array([-13.0, 9.5, -14.5])

    GPS_data = 1000.0 + np.concatenate([np.arange(40.0), 140.0 + np.arange(20.0)])
    angles = 2 * np.pi * (GPS_data - GPS_data[0]) / 600.0
    GPS_Coordinates = np.empty((GPS_data.size, 4, 3))
    transducer = np.empty((GPS_data.size, 3))
    for i, a in enumerate(angles):
        gps1 = (
            CDOG_reference
            + 5000.0 * up
            + 1000.0 * (np.cos(a) * east + np.sin(a) * north)
        )
        heading = -np.sin(a) * east + np.cos(a) * north
        body_to_ecef = np.column_stack([heading, np.cross(up, heading), up])
        GPS_Coordinates[i] = gps1 + grid @ body_to_ecef.T
        transducer[i] = gps1 + body_to_ecef @ lever

    dz_array = np.arange(4000.0, 6001.0, 100.0)
    angle_array = np.linspace(0.0, 90.0, 91)
    esv_matrix = np.full((dz_array.size, angle_array.size), 1500.0)
    times = ms.dog_travel_times(
        CDOG_reference, transducer, np.array([0.0]), dz_array, angle_array, esv_matrix
    )
    noise_s = np.random.default_rng(7).normal(0.0, 2e-5, GPS_data.size)
    arrival = GPS_data + times + 100.0 + noise_s
    arrival = arrival[:n_arrivals]
    CDOG_data = np.column_stack([np.floor(arrival), arrival - np.floor(arrival)])

    config = {
        **ms.CONFIG,
        "run_name": "synthetic",
        "gps1_to_others": grid.tolist(),
        "likelihood": "ar1",
        "clock_drift": True,
        "dogs": [1],
        "num_esv_splits": num_esv_splits,
        "offsets_s": [100.0],
        "outlier_mad_factor": None,
        "start_lever": (lever + 0.05).tolist(),
        "start_CDOG_aug": [[0.1, -0.1, 0.05]],
        "start_esv_bias": [0.0],
        "prior_CDOG_aug_center_m": [[0.0, 0.0, 0.0]],
        "n_burn": 100,
        "n_samples": 50,
    }
    problem = ms.build_problem(
        config,
        GPS_Coordinates,
        GPS_data,
        [CDOG_data],
        dz_array,
        angle_array,
        esv_matrix,
    )
    return config, problem


def test_iid_log_likelihood_matches_hand_computation():
    residuals = np.array([10.0, -20.0, 30.0])
    expected = -0.5 * (100.0 + 400.0 + 900.0) / 400.0 - 3 * np.log(20.0)

    value = ms.ar1_log_likelihood(
        residuals,
        np.array([True, False, False]),
        np.zeros(3, dtype=int),
        np.array([20.0]),
        np.array([0.0]),
    )

    assert value == pytest.approx(expected, rel=1e-14)


def test_ar1_log_likelihood_matches_hand_computation():
    # Two segments: [1, 2, -1] and [3]; sigma = 2 cm, phi = 0.5.
    residuals = np.array([1.0, 2.0, -1.0, 3.0])
    segment_start = np.array([True, False, False, True])
    innovation_sd = 2.0 * np.sqrt(1.0 - 0.5**2)
    whitened = np.array(
        [
            1.0 / 2.0,
            (2.0 - 0.5 * 1.0) / innovation_sd,
            (-1.0 - 0.5 * 2.0) / innovation_sd,
            3.0 / 2.0,
        ]
    )
    expected = -0.5 * np.sum(whitened**2) - 2 * np.log(2.0) - 2 * np.log(innovation_sd)

    value = ms.ar1_log_likelihood(
        residuals,
        segment_start,
        np.zeros(4, dtype=int),
        np.array([2.0]),
        np.array([0.5]),
    )

    assert value == pytest.approx(expected, rel=1e-14)


def test_ar1_with_zero_phi_equals_iid():
    rng = np.random.default_rng(1)
    residuals = rng.normal(0.0, 15.0, 50)
    pair_dog = np.repeat([0, 1], 25)
    segment_start = np.zeros(50, dtype=bool)
    segment_start[[0, 10, 25, 40]] = True
    sigma = np.array([12.0, 18.0])
    iid = -0.5 * np.sum((residuals / sigma[pair_dog]) ** 2) - np.sum(
        np.log(sigma[pair_dog])
    )

    value = ms.ar1_log_likelihood(
        residuals, segment_start, pair_dog, sigma, np.zeros(2)
    )

    assert value == pytest.approx(iid, rel=1e-13)


def test_prior_matches_configuration():
    model = ms.build_model(ms.run_config("ar1_drift"))
    layout = model["layout"]
    center = model["prior_center"]
    sd = model["prior_sd"]

    assert center[layout["lever"]].tolist() == [-13.1, 9.7, -14.0]
    assert sd[layout["lever"]].tolist() == [0.5, 0.5, 2.0]
    assert np.all(sd[layout["CDOG_aug"]] == 5.0)
    assert np.all(center[layout["esv_bias"]] == 0.0)
    assert np.all(sd[layout["esv_bias"]] == 2.0)
    assert np.all(center[layout["time_bias"]] == 0.0)
    assert np.all(sd[layout["time_bias"]] == 0.01)

    theta = np.where(np.isfinite(center), center, 0.5)  # phi = 0.5 is in bounds
    assert ms.log_prior(theta, model) == 0.0
    one_sd_moves = [
        (layout["lever"].start + 2, 2.0),
        (layout["lever"].start, 0.5),
        (layout["CDOG_aug"].start + 4, 5.0),
        (layout["esv_bias"].start, 2.0),
        (layout["time_bias"].start, 0.01),
        (layout["drift_rate"].start, 1e-6),
        (layout["log_sigma"].start, 1.0),
    ]
    for index, step in one_sd_moves:
        moved = theta.copy()
        moved[index] += step
        assert ms.log_prior(moved, model) == pytest.approx(-0.5)

    out_of_bounds = theta.copy()
    out_of_bounds[layout["phi"].start] = 0.9995
    assert ms.log_prior(out_of_bounds, model) == -np.inf


def test_run_config_names_the_output_folder_and_likelihoods_are_checked():
    config = ms.run_config("ar1_splits8")

    assert config["run_name"] == "ar1_splits8"
    assert config["num_esv_splits"] == 8 and ms.run_config("ar1")["num_esv_splits"] == 4
    assert ms.run_config("ar1", {"run_name": "test"})["run_name"] == "test"
    with pytest.raises(ValueError, match="likelihood must be one of"):
        ms.build_model({**config, "likelihood": "ar1_white"})
    with pytest.raises(ValueError, match="Unknown run variant"):
        ms.run_config("ar1_white")


def test_moon_pool_helper_reproduces_lever_prior_center():
    center = moon_pool_center_body_frame()

    assert np.round(center, 1).tolist() == ms.PRIOR_LEVER_CENTER_M[:2]


def test_residual_jacobian_time_bias_column_is_the_range_scale():
    config, problem = synthetic_problem()
    model = ms.build_model(config)

    jacobian = ms.residual_jacobian(model["start_theta"], model, problem)

    time_bias_column = jacobian[:, model["layout"]["time_bias"].start]
    np.testing.assert_allclose(time_bias_column, ms.RANGE_CM_PER_S, rtol=1e-6)


def test_residual_jacobian_matches_central_differences():
    config, problem = synthetic_problem(num_esv_splits=2)
    model = ms.build_model(config)
    # An ESV table linear in dz and beta, so grad c0 is nonzero and has no kinks.
    problem["esv_matrix"] = (
        1480.0
        + 0.005 * problem["dz_array"][:, None]
        + 0.2 * problem["angle_array"][None, :]
    )
    theta = model["start_theta"]
    # Steps large enough that roundoff in the differences stays below 1e-5.
    steps = np.full(model["geometric_end"], 0.1)
    steps[model["layout"]["time_bias"]] = 1e-5
    steps[model["layout"]["drift_rate"]] = 1e-9

    jacobian = ms.residual_jacobian(theta, model, problem)

    for k, step in enumerate(steps):
        plus, minus = theta.copy(), theta.copy()
        plus[k] += step
        minus[k] -= step
        difference = ms.residuals_cm(plus, model, problem) - ms.residuals_cm(
            minus, model, problem
        )
        np.testing.assert_allclose(
            jacobian[:, k],
            difference / (2 * step),
            rtol=1e-5,
            atol=1e-5 * np.max(np.abs(jacobian[:, k])),
            err_msg=model["names"][k],
        )


def test_single_dog_variants_keep_that_dogs_entries():
    """Per-DOG runs (own lever arm, R4 5) slice every per-DOG entry of CONFIG."""
    config = ms.run_config("ar1_dog3")
    j = ms.CONFIG["dogs"].index(3)
    assert config["dogs"] == [3]
    assert config["offsets_s"] == [ms.CONFIG["offsets_s"][j]]
    assert config["start_CDOG_aug"] == [ms.CONFIG["start_CDOG_aug"][j]]
    assert config["prior_CDOG_aug_center_m"] == [
        ms.CONFIG["prior_CDOG_aug_center_m"][j]
    ]
    model = ms.build_model(config)
    assert model["num_dogs"] == 1
    halves = [ms.run_config(f"ar1_common30_half{k}") for k in (1, 2)]
    assert halves[0]["gps_time_window_s"][1] == halves[1]["gps_time_window_s"][0]
    assert ms.CONFIG["gps_time_window_s"] is None


def test_time_block_mask_splits_into_alternating_blocks():
    t = 100.0 + np.arange(0.0, 3600.0, 1.0)
    a = ms.time_block_mask(t, 900.0, 0)
    b = ms.time_block_mask(t, 900.0, 1)
    assert not np.any(a & b) and np.all(a | b)
    assert a[:900].all() and not a[900:1800].any() and a[1800:2700].all()
    with pytest.raises(ValueError):
        ms.time_block_mask(t, 900.0, 2)


def test_repeatability_variants():
    """Balanced split, pinned lever and per-DOG final-model variants (R4 5)."""
    final = ms.run_config("ar1_common30")
    for name, parity in (("a", 0), ("b", 1)):
        config = ms.run_config(f"ar1_common30_alt15{name}")
        assert config["gps_time_blocks"] == [ms.ALT_BLOCK_S, parity]
        assert config["esv_model"] == final["esv_model"]
    for half in (1, 2):
        config = ms.run_config(f"ar1_common30_half{half}_pinlever")
        plain = ms.run_config(f"ar1_common30_half{half}")
        assert config["gps_time_window_s"] == plain["gps_time_window_s"]
        assert config["prior_lever_center_m"] == ms.FINAL_LEVER_M
        assert max(config["prior_lever_sd_m"]) <= 0.001
    config = ms.run_config("ar1_common30_dog4")
    assert config["dogs"] == [4] and config["esv_model"] == "common_windows"
    for suffix in ("", "_legs"):
        pinned = ms.run_config(f"ar1_common30{suffix}_dog4_pinlever")
        plain = ms.run_config(f"ar1_common30{suffix}_dog4")
        assert pinned["dogs"] == [4]
        assert pinned["gps_leg_windows_h"] == plain["gps_leg_windows_h"]
        assert pinned["prior_lever_center_m"] == ms.FINAL_LEVER_M
        assert max(pinned["prior_lever_sd_m"]) <= 0.001
    assert ms.CONFIG["gps_time_blocks"] is None


def test_select_epochs_keeps_survey_legs_in_time_order():
    t = np.arange(8.0, 16.0, 0.5) * 3600  # GPS hours 8.0 ... 15.5
    coords = np.arange(len(t))
    legs = [[9.0, 11.0], [12.4, 15.0]]
    kept_t, kept_coords = ms.select_epochs({"gps_leg_windows_h": legs}, t, coords)
    np.testing.assert_array_equal(
        kept_t / 3600, [9.0, 9.5, 10.0, 10.5, 11.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0]
    )
    np.testing.assert_array_equal(kept_coords, coords[np.isin(t, kept_t)])
    plain_t, _ = ms.select_epochs({}, t, coords)
    np.testing.assert_array_equal(plain_t, t)
    with pytest.raises(ValueError, match="gps_leg_windows_h"):
        ms.select_epochs({"gps_leg_windows_h": [[11.0, 9.0]]}, t, coords)
    with pytest.raises(ValueError, match="no GPS epochs"):
        ms.select_epochs({"gps_leg_windows_h": [[20.0, 21.0]]}, t, coords)


def test_leg_variants():
    """Both legs together (a cross), jointly and per DOG; no single-leg runs."""
    legs = [[9.0, 11.0], [12.4, 15.0]]
    config = ms.run_config("ar1_common30_legs")
    assert config["gps_leg_windows_h"] == legs
    assert config["esv_model"] == ms.run_config("ar1_common30")["esv_model"]
    per_dog = ms.run_config("ar1_common30_legs_dog3")
    assert per_dog["dogs"] == [3] and per_dog["gps_leg_windows_h"] == legs
    assert not any("leg1" in name or "leg2" in name for name in ms.RUN_VARIANTS)
    assert ms.CONFIG["gps_leg_windows_h"] is None


def test_split_index_matches_array_split_blocks():
    n_epochs, num_splits = 10, 4  # blocks of 3, 3, 2, 2 epochs
    expected = np.concatenate(
        [
            np.full(len(block), k)
            for k, block in enumerate(np.array_split(np.arange(n_epochs), num_splits))
        ]
    )
    epochs = np.array([0, 2, 3, 5, 6, 7, 8, 9])
    np.testing.assert_array_equal(
        ms.split_index(epochs, n_epochs, num_splits), expected[epochs]
    )
    np.testing.assert_array_equal(ms.split_index(np.arange(5), 5, 1), np.zeros(5))


def test_split_residuals_use_the_block_of_each_paired_epoch():
    # 50 of 60 epochs are paired, so splitting the pairs alone would move blocks.
    config, problem = synthetic_problem(num_esv_splits=3, n_arrivals=50)
    model = ms.build_model(config)
    theta = model["start_theta"].copy()
    theta[model["layout"]["esv_bias"]] = [0.3, -0.2, 0.5]
    params = ms.unpack(theta, model)

    trans = (problem["R_stacked"] @ params["lever"]).reshape(-1, 3) + problem["d"]
    times_all_epochs = ms.dog_travel_times(
        problem["CDOG_reference"] + params["CDOG_aug"][0],
        trans,
        params["esv_bias"][0],
        problem["dz_array"],
        problem["angle_array"],
        problem["esv_matrix"],
    )
    expected = (
        problem["pair_time_base"]
        + params["time_bias"][0]
        - params["drift_rate"][0] * problem["pair_t_from_mid"]
        - times_all_epochs[problem["pair_gps_index"]]
    ) * ms.RANGE_CM_PER_S
    assert problem["pair_gps_index"].max() < problem["n_epochs"] - 1
    np.testing.assert_allclose(
        ms.residuals_cm(theta, model, problem), expected, rtol=0, atol=1e-9
    )
