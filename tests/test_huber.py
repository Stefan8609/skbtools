import numpy as np
import pytest

from Inversion_Workflow.Inversion.Numba_xAline_Geiger_bias import (
    HUBER_K,
    huber_weights,
    lever_basis,
    lever_bias_geiger,
)
from Inversion_Workflow.MCMC_Functions import MCMC_sampler as ms
from test_mcmc_sampler import synthetic_problem
from test_offset_search import ANGLE, DZ, ESV, LEVER, OFFSET, OTHERS, TRUE_DT
from test_offset_search import _generate


def test_huber_weights_are_one_inside_and_k_scale_over_size_outside():
    residuals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 10.0])
    scale = 1.4826 * np.median(np.abs(residuals - np.median(residuals)))
    expected = np.minimum(1.0, HUBER_K * scale / np.maximum(np.abs(residuals), 1e-300))

    np.testing.assert_allclose(huber_weights(residuals, HUBER_K), expected, rtol=1e-14)
    np.testing.assert_array_equal(huber_weights(np.zeros(5), HUBER_K), np.ones(5))


def test_huber_gauss_newton_resists_moderate_outliers():
    """5 % of arrivals 100 us late (5 sd, inside the 6-MAD cut) bias least squares."""
    CDOG_mat, CDOG, GPS_Coordinates, GPS_time, _ = _generate(2e-5, 0.0, seed=3)
    late = np.random.default_rng(4).random(len(CDOG_mat)) < 0.05
    CDOG_mat = CDOG_mat.copy()
    CDOG_mat[late, 1] += 1e-4
    lever_origin, lever_rotation = lever_basis(GPS_Coordinates, OTHERS)
    errors = {}
    for huber_k in (0.0, HUBER_K):
        estimate, _, _, _ = lever_bias_geiger(
            CDOG + 1.0, CDOG_mat, GPS_time, lever_origin, lever_rotation, LEVER,
            OFFSET, DZ, ANGLE, ESV, huber_k=huber_k,
        )  # fmt: skip
        errors[huber_k] = abs(OFFSET - estimate[3] - TRUE_DT)

    assert errors[HUBER_K] < 0.5 * errors[0.0]


def test_huber_likelihood_tends_to_the_gaussian_for_large_k():
    rng = np.random.default_rng(2)
    residuals = rng.normal(0.0, 10.0, 40)
    segment_start = np.zeros(40, dtype=bool)
    segment_start[[0, 25]] = True
    pair_dog = np.zeros(40, dtype=int)
    sigma, phi = np.array([10.0]), np.array([0.6])
    whitened, innovation_sd = ms.whiten_ar1(
        residuals, segment_start, pair_dog, sigma, phi
    )

    huber = ms.huber_log_likelihood(whitened, innovation_sd, 50.0)
    gaussian = ms.ar1_log_likelihood(residuals, segment_start, pair_dog, sigma, phi)

    assert huber == pytest.approx(gaussian, rel=1e-12)


def test_huber_density_integrates_to_one():
    z = np.linspace(-60.0, 60.0, 600001)
    log_density = np.array(
        [ms.huber_log_likelihood(np.array([v]), np.ones(1), HUBER_K) for v in z[::100]]
    )
    # Values omit -1/2 log(2 pi), as the Gaussian ones do.
    density = np.exp(log_density - 0.5 * np.log(2 * np.pi))

    assert np.sum(density) * (z[100] - z[0]) == pytest.approx(1.0, abs=1e-4)


def test_huber_needs_an_iid_or_ar1_likelihood():
    with pytest.raises(ValueError, match="huber"):
        ms.build_model(ms.run_config("ar1_white", {"robust": "huber"}))
    with pytest.raises(ValueError, match="robust"):
        ms.build_model(ms.run_config("ar1", {"robust": "student"}))
    assert ms.run_config("ar1_common30_huber")["robust"] == "huber"
    model = ms.build_model(ms.run_config("ar1", {"robust": "huber"}))
    assert model["config"]["huber_k"] == HUBER_K


def test_huber_laplace_mode_agrees_with_gaussian_without_outliers():
    config, problem = synthetic_problem()
    modes, sds = {}, {}
    for robust in (None, "huber"):
        model = ms.build_model({**config, "robust": robust})
        theta, cov, _, _ = ms.laplace_approximation(model, problem)
        position = model["layout"]["CDOG_aug"]
        modes[robust] = theta[position]
        sds[robust] = np.sqrt(np.diag(cov)[position])

    # Gaussian data: the modes differ by well under one posterior sd.
    assert np.all(np.abs(modes["huber"] - modes[None]) < 0.5 * sds[None])
