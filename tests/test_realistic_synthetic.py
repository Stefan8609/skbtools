import numpy as np
import pytest

from bermuda_data import gps_data_path
from Inversion_Workflow.Forward_Model.Find_ESV import load_esv_table
from Inversion_Workflow.Forward_Model.Find_Transponder import findTransponder
from Inversion_Workflow.Synthetic import Realistic_Synthetic as rs
from Inversion_Workflow.Synthetic import Realistic_Synthetic_Ensemble as ens

TABLE_PATH = gps_data_path("ESV_Tables/global_table_esv_synth_ref.mat")
needs_data = pytest.mark.skipif(
    not TABLE_PATH.exists(), reason="Bermuda data and synthetic ESV tables not present"
)


def _table():
    return load_esv_table(TABLE_PATH)


def test_current_towards_the_dog_shortens_the_travel_time():
    """dT = -(u . dx_h) / c_eff^2: 5 cm/s along a 5 km horizontal path, 1500 m/s."""
    dog = np.array([0.0, 0.0, -5000.0])
    transponder = np.array([[-5000.0, 0.0, 0.0], [5000.0, 0.0, 0.0]])
    slant = np.hypot(5000.0, 5000.0)
    times = np.full(2, slant / 1500.0)
    current = np.array([[0.05, 0.0], [0.05, 0.0]])  # eastward
    delay = rs.current_delay_s(transponder, dog, times, current)
    expected = 0.05 * 5000.0 / 1500.0**2
    np.testing.assert_allclose(delay, [-expected, expected], rtol=1e-12)


def test_gradient_is_the_value_at_the_ray_midpoint():
    dog = np.array([2000.0, 0.0, -5000.0])
    transponder = np.array([[0.0, 0.0, 0.0], [6000.0, 4000.0, 0.0]])
    dc = rs.dc_gradient_mps(transponder, dog, (0.005, 0.002))
    np.testing.assert_allclose(dc, [0.005 * 1.0, 0.005 * 4.0 + 0.002 * 2.0])


def test_dc_series_random_walk_size_and_seed():
    t = 20000.0 + np.arange(0.0, 14 * 3600.0, 60.0)
    knobs = {
        **rs.ZERO_KNOBS,
        "dc_series": "random_walk",
        "dc_random_walk_mps_per_sqrt_h": 0.05,
    }
    walks = np.array([rs.dc_series_mps(t, knobs, seed) for seed in range(200)])
    hourly = walks[:, 60] - walks[:, 0]  # one hour apart
    assert walks[:, 0].max() == 0.0
    assert abs(hourly.std() / 0.05 - 1) < 0.15
    np.testing.assert_array_equal(walks[3], rs.dc_series_mps(t, knobs, 3))


def test_dc_series_observed():
    t = np.array([20111.0, 21911.0 + 1.0, 81199.0])
    observed = rs.dc_series_mps(t, {**rs.ZERO_KNOBS, "dc_series": "observed"}, 0)
    np.testing.assert_allclose(observed, rs.OBSERVED_DC_MPS[[0, 1, -1]])


def test_gauss_markov_sd_and_correlation_time():
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 200000.0)
    x = rs.gauss_markov(t, [0.02, 0.05], 600.0, rng)
    np.testing.assert_allclose(x.std(axis=0), [0.02, 0.05], rtol=0.15)
    lagged = np.corrcoef(x[:-600, 0], x[600:, 0])[0, 1]
    assert abs(lagged - np.exp(-1)) < 0.1


def test_cross_pings_only_on_its_diagonals():
    position, heading, pinging = rs.cross_track(61201)  # the Bermuda length
    step = np.linalg.norm(np.diff(position, axis=0), axis=1)
    np.testing.assert_allclose(np.median(step), rs.TRACK_SPEED_MPS)
    assert np.all(np.abs(position) <= rs.CROSS_HALF_SIZE_M + 1e-6)
    east, north = position[pinging].T
    np.testing.assert_allclose(np.abs(east), np.abs(north), atol=1e-6)
    np.testing.assert_allclose(np.abs(np.sin(2 * heading[pinging])), 1.0)
    # Silent edges: the top and bottom, sailed west.
    edges = position[~pinging]
    np.testing.assert_allclose(np.abs(edges[:, 1]), rs.CROSS_HALF_SIZE_M, atol=1e-6)
    np.testing.assert_allclose(heading[~pinging], -np.pi / 2)
    # Two whole loops: each diagonal half is sailed equally often, and the
    # diagonals take sqrt(2) / (1 + sqrt(2)) of the time.
    quadrant_counts = np.unique(np.sign(position[pinging]), axis=0, return_counts=True)
    assert quadrant_counts[1].min() > 0.99 * quadrant_counts[1].max()
    assert pinging.mean() == pytest.approx(np.sqrt(2) / (1 + np.sqrt(2)), abs=0.01)


def test_coverage_cells_carry_track_and_ocean_model_and_summary_table(tmp_path):
    cells = ens.experiment_cells("coverage", "hycom", "cross")
    names = [name for name, _, _ in cells]
    assert names[0] == "observed_lever_fixed_hycom_cross"
    assert all(name.endswith("_hycom_cross") for name in names)
    for _, knobs, settings in cells:
        assert knobs["track"] == "cross" and "dropouts" not in knobs
        assert knobs["current_mps"] == (0.015, -0.111)
        assert settings["esv_table"] == ens.PROFILE_ERROR_TABLE
    assert ens.run_label() == ""
    with pytest.raises(ValueError):
        ens.experiment_cells("coverage", "glorys", "hourglass")
    rows = {
        "cell": ["random_lever_fixed_cross"] * 3,
        "DOG": [3, 3, 3],
        "failed": ["", "", "diverged"],
        "wrong_second": [0, 0, 0],
        "E_err_cm": [3.0, 1.0, 50.0],
        "N_err_cm": [4.0, 0.0, 50.0],
        "U_err_cm": [-2.0, 4.0, 50.0],
        "E_sd_ar1_cm": [1.0, 1.0, 1.0],
        "N_sd_ar1_cm": [1.0, 1.0, 1.0],
        "U_sd_ar1_cm": [1.0, 3.0, 1.0],
    }
    path = tmp_path / "coverage_cross.csv"
    ens.pd.DataFrame(rows).to_csv(path, index=False)
    row = ens.summary_table(path).iloc[0]
    assert (row["n"], row["n_excluded"]) == (2, 1)
    assert row["horizontal_bias_cm"] == pytest.approx(np.hypot(2.0, 2.0))
    assert row["vertical_bias_cm"] == pytest.approx(1.0)
    assert row["horizontal_rms_cm"] == pytest.approx(np.sqrt((25 + 1) / 2))
    assert row["horizontal_coverage_95"] == pytest.approx(0.5)
    assert row["vertical_coverage_95"] == pytest.approx(0.5)
    assert (tmp_path / "coverage_cross_summary.csv").exists()


def test_merge_task_csvs_joins_tasks_and_rejects_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(ens, "OUTPUT_DIR", tmp_path)
    row = {"cell": "random_lever_fixed_cross", "DOG": 3, "E_err_cm": 1.0}
    ens.pd.DataFrame([{**row, "seed": 0}]).to_csv(tmp_path / "coverage_cross.csv")
    task = tmp_path / "coverage_cross_seed0001.csv"
    ens.pd.DataFrame([{**row, "seed": 1}]).to_csv(task)
    merged = ens.pd.read_csv(ens.merge_task_csvs("coverage", track="cross"))
    assert list(merged["seed"]) == [0, 1]
    repeat = tmp_path / "coverage_cross_seed0002.csv"
    ens.pd.DataFrame([{**row, "seed": 0}]).to_csv(repeat)
    with pytest.raises(ValueError):
        ens.merge_task_csvs("coverage", track="cross")


@pytest.mark.parametrize(
    "knobs",
    [
        {"no_such_knob": 1.0},
        {"dc_series": "spline"},
        {"current_mps": (0.1, 0.0, 0.0)},
        {"timing_noise_s": -1e-6},
        {"dropouts": "random"},
        {"track": "hourglass"},
        {"track": "cross", "dropouts": "real_pattern"},
        {"gnss_common_tau_s": 0.0},
    ],
)
def test_invalid_knobs_raise(knobs):
    with pytest.raises(ValueError):
        rs.check_knobs(knobs)


@needs_data
def test_zero_knobs_reproduce_bermuda_trajectory():
    from Inversion_Workflow.Synthetic.Synthetic_Bermuda_Trajectory import (
        bermuda_trajectory,
    )

    table = _table()
    out = rs.realistic_synthetic(3, {"timing_noise_s": 2e-5}, 7, *table)
    np.random.seed([7, 3])
    expected = bermuda_trajectory(2e-5, 0.0, 0.0, 0.0, *table, DOG_num=3)
    for got, want in zip(out[:5], expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert out[5]["delay_s"] == {}


@needs_data
@pytest.mark.slow
def test_cross_survey_drops_the_edge_pings():
    table = _table()
    CDOG_data, _, GPS_Coordinates, GPS_data, _, truth = rs.realistic_synthetic(
        4, {"track": "cross"}, 0, *table
    )
    pinging = rs.cross_track(len(GPS_data))[2]
    np.testing.assert_array_equal(truth["keep"], pinging)
    assert len(CDOG_data) == pinging.sum()
    assert len(GPS_Coordinates) == len(GPS_data)  # the ship's GNSS keeps every epoch


@needs_data
@pytest.mark.slow
def test_knobs_act_as_documented():
    """Transmit delay is added to the arrivals, common GNSS error moves the
    transducer 1:1, and the real dropout pattern keeps DOG 1's paired fraction."""
    table = _table()
    base = rs.realistic_synthetic(1, {}, 2, *table)
    knobs = {
        "transmit_delay_s": 30e-6,
        "gnss_common_sd_m": (0.02, 0.02, 0.05),
        "dropouts": "real_pattern",
    }
    CDOG_data, _, GPS_Coordinates, _, transponder, truth = rs.realistic_synthetic(
        1, knobs, 2, *table
    )
    keep = truth["keep"]
    arrival = CDOG_data[:, 0] + CDOG_data[:, 1]
    base_arrival = (base[0][:, 0] + base[0][:, 1])[keep]
    np.testing.assert_allclose(arrival - base_arrival, 30e-6, atol=1e-9)

    observed = findTransponder(GPS_Coordinates, rs.GPS1_TO_OTHERS, truth["lever"])
    moved_enu = (observed - transponder) @ rs.enu_rotation().T
    np.testing.assert_allclose(moved_enu, truth["gnss_common_enu_m"], atol=1e-6)

    # 46 221 of 59 992 GPS epochs have a DOG 1 pair in the real data.
    assert abs(keep.mean() - 46221 / 59992) < 0.01


def test_presets_are_valid_knobs_on_both_tracks_and_ocean_models():
    for preset in ens.PRESETS:
        for model in ens.OCEAN_MODELS:
            for track in ("bermuda", "cross"):
                rs.check_knobs(ens.full_preset(preset, model, track))


def test_budget_inverts_only_the_full_preset_with_profile_error():
    budget = {name: cell for name, *cell in ens.experiment_cells("budget")}
    knobs, settings = budget["random_only_current"]
    assert set(knobs) == {"current_mps", "track"} and "esv_table" not in settings
    assert budget["random_all"][1]["esv_table"] == ens.PROFILE_ERROR_TABLE
    knobs, settings = budget["random_only_esv_profile"]
    assert knobs == {"track": "bermuda"}
    assert settings["esv_table"] == ens.PROFILE_ERROR_TABLE
    knobs, settings = budget["random_without_esv_profile"]
    assert knobs == budget["random_all"][0] and "esv_table" not in settings
    cross = [name for name, _, _ in ens.experiment_cells("budget", track="cross")]
    assert "random_only_dropouts_cross" not in cross


def test_synthetic_mcmc_budget_knobs(monkeypatch):
    """Budget runs: the floor plus one group, as in the full preset."""
    from Inversion_Workflow.Synthetic import Realistic_Synthetic_MCMC as sm

    monkeypatch.setattr(sm, "ONLY", None)
    full = sm.survey_knobs()
    monkeypatch.setattr(sm, "ONLY", "current")
    knobs = sm.survey_knobs()
    assert knobs["current_mps"] == full["current_mps"]
    assert knobs["dropouts"] == "real_pattern" and knobs["timing_noise_s"] > 0
    assert "dc_series" not in knobs
    monkeypatch.setattr(sm, "ONLY", "esv_profile")
    assert set(sm.survey_knobs()) == {"timing_noise_s", "dropouts", "track"}
    monkeypatch.setattr(sm, "TRACK", "cross")
    assert set(sm.survey_knobs()) == {"timing_noise_s", "track"}
    monkeypatch.setattr(sm, "ONLY", "transmit")
    with pytest.raises(ValueError, match="SYN_ONLY"):
        sm.survey_knobs()


def test_survey_rows_report_error_width_and_coverage():
    from Inversion_Workflow.Synthetic import Realistic_Synthetic_MCMC as sm

    rng = np.random.default_rng(0)
    n = 4000
    truth = {
        "dogs": np.array([3]),
        "CDOG_aug": np.array([[100.0, 200.0, 300.0]]),
        "prior_CDOG_aug_center_m": np.array([[101.0, 200.0, 300.0]]),
        "lever": np.array([-12.0, 9.0, -14.0]),
        "dt_s": np.array([1991.0]),
        "dc_window_mps": np.array([[0.01, np.nan]]),
    }
    east = rs.enu_rotation()[0]
    draws = {
        # 10 cm east of the truth with 1 cm sd: outside the 95 % interval in E only.
        "CDOG_aug": truth["CDOG_aug"] + 0.10 * east + rng.normal(0, 0.01, (n, 1, 3)),
        "lever": truth["lever"] + rng.normal(0, 0.02, (n, 3)),
        "dt": truth["dt_s"] + 5e-6 + rng.normal(0, 1e-6, (n, 1)),
        "esv_bias": np.full((n, 1, 2), 0.03),
        "sigma_cm": np.full((n, 1), 6.0),
        "phi": np.full((n, 1), 0.7),
    }
    (row,) = sm.survey_rows(7, truth, draws, [1234], np.nan)
    assert (row["seed"], row["DOG"], row["n_pairs"]) == (7, 3, 1234)
    assert row["E_err_cm"] == pytest.approx(10.0, abs=0.1)
    assert row["E_sd_cm"] == pytest.approx(1.0, rel=0.1)
    assert (row["E_in95"], row["N_in95"], row["U_in95"]) == (0, 1, 1)
    assert row["lever_x_in95"] == 1 and row["dt_in95"] == 0
    assert row["dt_err_us"] == pytest.approx(5.0, abs=0.1)
    assert row["dc_mean_err_mps"] == pytest.approx(0.02)
