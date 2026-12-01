import jax.numpy as jnp
import numpy as np
import pytest

from Inversion_Workflow.MCMC_Functions import MCMC_Numpyro as mn
from Inversion_Workflow.MCMC_Functions import MCMC_sampler as ms

from test_common_windows import common_model, two_dog_problem
from test_mcmc_sampler import synthetic_problem


def perturbed_theta(model, seed=0):
    """Start vector moved off the start model, with phi and a drift set."""
    rng = np.random.default_rng(seed)
    layout = model["layout"]
    theta = model["start_theta"] + 1e-3 * rng.normal(size=len(model["names"]))
    theta[layout["time_bias"]] = 1e-5
    if "drift_rate" in layout:
        theta[layout["drift_rate"]] = 1e-9
    theta[layout["phi"]] = 0.6
    return theta


def as_blocks(theta, model):
    return {block: jnp.asarray(theta[s]) for block, s in model["layout"].items()}


@pytest.mark.parametrize("num_esv_splits", [1, 3])
def test_residuals_match_the_numba_model_with_esv_splits(num_esv_splits):
    config, problem = synthetic_problem(num_esv_splits)
    model = ms.build_model(config)
    theta = perturbed_theta(model)

    residuals = mn.residuals_cm(as_blocks(theta, model), mn.jax_data(model, problem))

    assert residuals.dtype == jnp.float64
    np.testing.assert_allclose(
        residuals, ms.residuals_cm(theta, model, problem), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("robust", [None, "huber"])
def test_common_window_log_likelihood_matches_the_sampler(robust):
    config, problem, _, _ = two_dog_problem(noise_s=2e-5, gap=(1800.0, 12600.0))
    model = common_model({**config, "robust": robust}, problem)
    data = mn.jax_data(model, problem)
    huber_k = None if robust is None else config["huber_k"]

    for seed in (0, 1):
        theta = perturbed_theta(model, seed)
        value = mn.log_likelihood(as_blocks(theta, model), data, huber_k)

        assert float(value) == pytest.approx(
            ms.log_likelihood(theta, model, problem), rel=1e-10
        )


def test_run_chain_rejects_the_white_noise_likelihood(tmp_path):
    config, problem = synthetic_problem()
    model = ms.build_model({**config, **ms.AR1_WHITE})

    with pytest.raises(ValueError, match="likelihood 'iid' or 'ar1'"):
        mn.run_chain(0, model, problem, tmp_path / "chain.npz")


@pytest.mark.slow
def test_nuts_chain_is_reproducible_and_read_by_load_chain(tmp_path):
    config, problem = synthetic_problem()
    model = ms.build_model({**config, "n_burn": 100, "n_samples": 50, "thin": 1})

    first = mn.run_chain(0, model, problem, tmp_path / "a.npz")
    second = mn.run_chain(0, model, problem, tmp_path / "b.npz")
    kept = mn.run_chain(1, model, problem, tmp_path / "a.npz")
    chain = ms.load_chain(tmp_path / "a.npz")

    np.testing.assert_array_equal(first["theta_samples"], second["theta_samples"])
    np.testing.assert_array_equal(first["theta_samples"], kept["theta_samples"])
    assert chain["theta_samples"].shape == (50, len(model["names"]))
    _, gauss_newton_cov, _, _ = ms.laplace_approximation(model, problem)
    geometric = slice(0, model["geometric_end"])
    np.testing.assert_allclose(
        np.diag(chain["inverse_mass_matrix"])[geometric],
        np.diag(gauss_newton_cov)[geometric],
        rtol=0.01,
    )
    assert float(chain["acceptance_rate_sampling"]) > 0.5
    assert np.all(np.isfinite(chain["logpost"]))
    assert chain["dt"].shape == (50, 1) and chain["CDOG_aug"].shape == (50, 1, 3)
    assert np.all(np.abs(chain["phi"]) < 0.999)
