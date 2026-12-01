"""NUTS sampler (NumPyro) for the joint Bermuda model of MCMC_sampler.py.

The configuration, fixed pairs, parameter layout, priors and chain-file keys are
those of MCMC_sampler.py, so MCMC_diagnostics.py and MCMC_posterior_summary.py read
the chains unchanged. The travel-time model is rewritten in JAX so that NumPyro
can differentiate it. Likelihoods "iid" and "ar1" are supported, with ESV splits
or common windows, clock drift and Huber innovations.

Each chain starts from a draw of the Laplace approximation (the Gauss-Newton mode
and the inverse Hessian of the log posterior there), whose covariance is the fixed
mass matrix; NumPyro adapts the step size during warm-up. Chains are
written to ``Output/MCMC_Chains/<variant>_nuts/chain_<NN>.npz``.
"""

import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from numpyro.infer.util import constrain_fn, potential_energy, unconstrain_fn

from Inversion_Workflow.MCMC_Functions import MCMC_sampler as ms

# ECEF metres and GPS seconds need float64; JAX defaults to float32.
numpyro.enable_x64()

# Run lengths per chain, replacing the Metropolis values of each variant:
# n_burn is the NUTS warm-up, and every draw is kept.
NUTS_RUN = {"n_burn": 500, "n_samples": 1000, "thin": 1}


def nuts_config(variant, overrides=None):
    """Configuration of ``variant`` (MCMC_sampler.RUN_VARIANTS) for a NUTS run."""
    return ms.run_config(
        variant, {**NUTS_RUN, "run_name": f"{variant}_nuts", **(overrides or {})}
    )


def geodetic_height(coords):
    """WGS84 ellipsoidal height (m) of ECEF points (N, 3), as ECEF_Geodetic."""
    a = 6378137.0
    b = a * (1.0 - 1.0 / 298.257223563)
    e2 = (a**2 - b**2) / a**2
    p = jnp.hypot(coords[:, 0], coords[:, 1])
    # Fixed-point iterations on the latitude, starting from zero height.
    N, h = 1.0, 0.0
    for _ in range(3):
        latitude = jnp.arctan2(coords[:, 2], p * (1.0 - e2 * N / (N + h)))
        cs, sn = jnp.cos(latitude), jnp.sin(latitude)
        N = a**2 / jnp.sqrt((a * cs) ** 2 + (b * sn) ** 2)
        h = p / cs - N
    return h


def find_esv(beta, dz, dz_array, angle_array, esv_matrix):
    """Bilinear ESV (m/s) at each (beta in deg, dz in m), clamped to the table."""
    z = jnp.clip(dz, dz_array[0], dz_array[-1])
    b = jnp.clip(beta, angle_array[0], angle_array[-1])
    i = jnp.clip(jnp.searchsorted(dz_array, z) - 1, 0, dz_array.shape[0] - 2)
    j = jnp.clip(jnp.searchsorted(angle_array, b) - 1, 0, angle_array.shape[0] - 2)
    fz = (z - dz_array[i]) / (dz_array[i + 1] - dz_array[i])
    fb = (b - angle_array[j]) / (angle_array[j + 1] - angle_array[j])
    return (
        (1.0 - fz) * (1.0 - fb) * esv_matrix[i, j]
        + fz * (1.0 - fb) * esv_matrix[i + 1, j]
        + (1.0 - fz) * fb * esv_matrix[i, j + 1]
        + fz * fb * esv_matrix[i + 1, j + 1]
    )


def jax_data(model, problem):
    """Per-pair arrays of the fixed-pair problem, in DOG order, as JAX arrays.

    ``dog`` (n_pairs, n_dogs) is 1 in the column of each pair's DOG, and
    ``esv_design`` maps the dc parameters to the dc of each pair. Products with
    these matrices differentiate much faster in JAX than indexing by DOG.
    """
    num_dogs, num_splits = model["num_dogs"], model["num_splits"]
    epochs, pair_dog = problem["pair_gps_index"], problem["pair_dog"]
    dog = np.eye(num_dogs)[pair_dog]
    if problem.get("epoch_window") is not None:
        # Columns: esv_offset per DOG, then the free windows of the zero-mean series.
        series = ms.common_series_matrix(num_splits)[problem["pair_window"]]
        esv_design = np.hstack([dog, series])
    else:
        block = ms.split_index(epochs, problem["n_epochs"], num_splits)
        esv_design = np.eye(num_dogs * num_splits)[pair_dog * num_splits + block]
    data = {
        "R": problem["R_stacked"].reshape(-1, 3, 3)[epochs],
        "d": problem["d"][epochs],
        "dog": dog,
        "esv_design": esv_design,
    }
    for key in (
        "CDOG_reference",
        "pair_time_base",
        "pair_t_from_mid",
        "segment_start",
        "dz_array",
        "angle_array",
        "esv_matrix",
    ):
        data[key] = problem[key]
    return {key: jnp.asarray(value) for key, value in data.items()}


def residuals_cm(params, data):
    """Range residuals (cm), observed minus modelled, for all pairs in DOG order.

    ``params`` maps each block of the parameter layout to its values.
    """
    dog = data["dog"]
    transducer = jnp.einsum("nab,b->na", data["R"], params["lever"]) + data["d"]
    DOG_position = data["CDOG_reference"] + params["CDOG_aug"].reshape(-1, 3)
    distance = jnp.linalg.norm(transducer - dog @ DOG_position, axis=1)
    dz = geodetic_height(transducer) - dog @ geodetic_height(DOG_position)
    beta = jnp.degrees(jnp.arcsin(dz / distance))
    esv = find_esv(beta, dz, data["dz_array"], data["angle_array"], data["esv_matrix"])
    dc_blocks = ("esv_bias", "esv_offset", "esv_common")
    dc = data["esv_design"] @ jnp.concatenate(
        [params[block] for block in dc_blocks if block in params]
    )
    clock = dog @ params["time_bias"]
    if "drift_rate" in params:
        clock = clock - (dog @ params["drift_rate"]) * data["pair_t_from_mid"]
    return (data["pair_time_base"] + clock - distance / (esv + dc)) * ms.RANGE_CM_PER_S


def log_likelihood(params, data, huber_k=None):
    """AR(1) log-likelihood of the residuals, as MCMC_sampler.log_likelihood.

    Within a segment r_i = phi r_(i-1) + innovation, with sd sigma sqrt(1 - phi^2);
    a segment start has sd sigma. Without "phi" the residuals are independent.
    With ``huber_k`` the innovations follow a Huber density.
    """
    dog = data["dog"]
    residuals = residuals_cm(params, data)
    phi = dog @ params["phi"] if "phi" in params else 0.0
    rho = jnp.where(data["segment_start"], 0.0, phi)
    innovation_sd = jnp.exp(dog @ params["log_sigma"]) * jnp.sqrt(1.0 - rho**2)
    previous = jnp.concatenate([jnp.zeros(1), residuals[:-1]])
    z = (residuals - rho * previous) / innovation_sd
    if huber_k is None:
        return jnp.sum(-0.5 * z**2 - jnp.log(innovation_sd))
    k = huber_k
    size = jnp.abs(z)
    huber_rho = jnp.where(size <= k, 0.5 * z**2, k * size - 0.5 * k**2)
    # Normalizing constant of the Huber density relative to the Gaussian one.
    log_c = math.log(
        math.erf(k / math.sqrt(2)) + math.sqrt(2 / math.pi) / k * math.exp(-0.5 * k * k)
    )
    return jnp.sum(-huber_rho - log_c - jnp.log(innovation_sd))


def numpyro_model(model, data):
    """NumPyro model: one site per parameter block with the priors of build_model."""
    config = model["config"]
    params = {}
    for block, entries in model["layout"].items():
        if block == "phi":
            n_phi = entries.stop - entries.start
            prior = dist.Uniform(*config["prior_phi_bounds"]).expand([n_phi])
        else:
            prior = dist.Normal(
                model["prior_center"][entries], model["prior_sd"][entries]
            )
        params[block] = numpyro.sample(block, prior.to_event(1))
    huber_k = float(config["huber_k"]) if config.get("robust") == "huber" else None
    numpyro.factor("log_likelihood", log_likelihood(params, data, huber_k))


def laplace_start(chain_index, model, problem, data):
    """Mode, mass matrix and overdispersed start of one chain.

    The mode (n_params,) is that of MCMC_sampler.laplace_approximation. The
    covariance (n_params, n_params) is the inverse Hessian of the negative log
    posterior there, in NumPyro's unconstrained coordinates (phi as a logit), and
    serves as the inverse mass matrix. The start is a draw from that Gaussian,
    widened by ``overdispersion``, as a dict of parameter blocks.
    """
    config, layout = model["config"], model["layout"]
    model_fn = partial(numpyro_model, model)

    def blocks_of(vector):
        return {block: vector[entries] for block, entries in layout.items()}

    def negative_log_posterior(vector):
        return potential_energy(model_fn, (data,), {}, blocks_of(vector))

    mode, _, _, _ = ms.laplace_approximation(model, problem)
    unconstrained = unconstrain_fn(model_fn, (data,), {}, blocks_of(jnp.asarray(mode)))
    center = np.concatenate([unconstrained[block] for block in layout])
    hessian = jax.jit(jax.hessian(negative_log_posterior))(jnp.asarray(center))
    cov = np.linalg.inv(hessian)
    rng = np.random.default_rng([config["seed"], chain_index])
    draw = center + config["overdispersion"] * np.linalg.cholesky(
        cov
    ) @ rng.standard_normal(center.shape[0])
    start = constrain_fn(model_fn, (data,), {}, blocks_of(jnp.asarray(draw)))
    return mode, cov, start


def run_chain(chain_index, model, problem, out_path):
    """Run one NUTS chain and save it to ``out_path``; returns the saved arrays.

    A chain file that already exists is returned as it is.
    """
    config = model["config"]
    layout = model["layout"]
    if config["likelihood"] not in ("iid", "ar1") or config["fix_phi"]:
        raise ValueError(
            "MCMC_Numpyro supports likelihood 'iid' or 'ar1' with phi sampled; got "
            f"{config['likelihood']!r}, fix_phi {config['fix_phi']}"
        )
    out_path = Path(out_path)
    if out_path.exists():
        print(f"[chain {chain_index}] already complete: {out_path}", flush=True)
        with np.load(out_path) as saved:
            return dict(saved)
    data = jax_data(model, problem)
    mode, cov, start = laplace_start(chain_index, model, problem, data)
    blocks = tuple(layout)
    kernel = NUTS(
        partial(numpyro_model, model),
        dense_mass=[blocks],
        inverse_mass_matrix={blocks: cov},
        adapt_mass_matrix=False,
        init_strategy=init_to_value(values=start),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=config["n_burn"],
        num_samples=config["n_samples"],
        progress_bar=sys.stdout.isatty(),
    )
    clock = time.time()
    mcmc.run(
        jax.random.PRNGKey(config["seed"] + chain_index),
        data,
        extra_fields=("accept_prob", "num_steps", "diverging", "adapt_state.step_size"),
    )
    elapsed = time.time() - clock
    samples = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    theta_samples = np.concatenate(
        [np.asarray(samples[block]) for block in blocks], axis=1
    )
    logpost, loglike = np.array(
        [ms.log_posterior(theta, model, problem) for theta in theta_samples]
    ).T
    n_diverging = int(np.sum(extra["diverging"]))
    print(
        f"[chain {chain_index}] {config['n_samples']} draws in {elapsed:.0f} s: "
        f"acceptance {float(np.mean(extra['accept_prob'])):.3f}, step size "
        f"{float(extra['adapt_state.step_size'][-1]):.3f}, mean leapfrog steps "
        f"{float(np.mean(extra['num_steps'])):.1f}, divergences {n_diverging}",
        flush=True,
    )

    commit, dirty = ms.git_revision()
    metadata = {
        "chain_index": int(chain_index),
        "seed": [int(config["seed"]), int(chain_index)],
        "sampler": "NumPyro NUTS, fixed dense mass matrix from the Hessian at the mode",
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "jax": jax.__version__,
        "numpyro": numpyro.__version__,
        "param_names": model["names"],
        "dropped_pairs": problem["dropped_pairs"],
        "input_files": problem["input_files"],
        "time_bias_convention": "dt = offset - time_bias; outputs report dt",
        "sampling_seconds": elapsed,
    }
    arrays = {
        "theta_samples": theta_samples,
        "loglike": loglike,
        "logpost": logpost,
        "param_names": np.array(model["names"]),
        "acceptance_rate_sampling": np.mean(extra["accept_prob"]),
        "num_steps": np.asarray(extra["num_steps"]),
        "n_diverging": np.array(n_diverging),
        "step_size": np.asarray(extra["adapt_state.step_size"][-1]),
        # Kept for MCMC_diagnostics: NUTS has no Metropolis adaptation windows.
        "window_acceptance": np.array([]),
        "n_done": np.array(config["n_samples"]),
        "n_total": np.array(config["n_samples"]),
        "config_json": np.array(json.dumps(config, sort_keys=True)),
        "metadata_json": np.array(json.dumps(metadata, sort_keys=True)),
        "start_theta": np.concatenate([start[block] for block in blocks]),
        "laplace_theta": mode,
        # Unconstrained coordinates: phi is a logit on its prior interval.
        "inverse_mass_matrix": cov,
        "fixed_phi": np.array([]),
        "prior_center": model["prior_center"],
        "prior_sd": model["prior_sd"],
        "CDOG_reference": problem["CDOG_reference"],
        "offsets_s": problem["offsets"],
        "t_mid_s": problem["t_mid"],
        "pair_counts": problem["pair_counts"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    return arrays


if __name__ == "__main__":
    # One chain per process: MCMC_RUN picks the variant, the array index the chain.
    config = nuts_config(os.environ.get("MCMC_RUN", "ar1_common30"))
    chain_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    model, problem = ms.setup_bermuda(config)
    run_chain(chain_index, model, problem, ms.chain_output_path(config, chain_index))
