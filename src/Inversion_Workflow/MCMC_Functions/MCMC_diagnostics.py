"""Convergence diagnostics for a run of Bermuda MCMC chains.

Combines the chains of one run (Output/MCMC_Chains/<run_name>/chain_*.npz) and
reports, per parameter, ArviZ's rank-normalized split R-hat and bulk and tail
effective sample sizes (Vehtari et al. 2021, Bayesian Analysis 16, 667), the
acceptance rates, and ArviZ trace and autocorrelation plots. Samples are the
saved, thinned draws, so ESS counts thinned draws.
"""

import csv
import json

import arviz as az
import numpy as np

from Inversion_Workflow.MCMC_Functions.MCMC_sampler import load_chain
from bermuda_data import gps_output_path

RHAT_LIMIT = 1.01
ESS_MINIMUM = 400


def load_run(run_name):
    """Load every chain of a run; check they share one configuration and commit.

    Returns a list of dicts with the chain's arrays, sorted by chain index.
    """
    paths = sorted(gps_output_path("MCMC_Chains", run_name).glob("chain_*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"No chains in {gps_output_path('MCMC_Chains', run_name)}"
        )
    chains = []
    for path in paths:
        chain = load_chain(path)
        chain["path"] = path
        chain["metadata"] = json.loads(str(chain["metadata_json"]))
        chains.append(chain)

    configs = {str(chain["config_json"]) for chain in chains}
    commits = {chain["metadata"]["git_commit"] for chain in chains}
    if len(configs) != 1:
        raise ValueError(f"Chains of {run_name} were run with different configurations")
    if len(commits) != 1:
        print(f"WARNING: chains of {run_name} come from commits {sorted(commits)}")
    unfinished = [
        c["path"].name for c in chains if int(c["n_done"]) < int(c["n_total"])
    ]
    if unfinished:
        print(f"WARNING: unfinished chains (partial samples used): {unfinished}")
    return chains


def pooled_run(run_name):
    """All saved draws of a run pooled into one dict, for plotting.

    Uses the per-draw keys of the chain files (``lever``, ``CDOG_aug``,
    ``esv_bias``, ``dt`` (offset - time_bias), ``drift_rate``, ``sigma_cm``,
    ``phi``, ``loglike``, ``logpost``, ``theta_samples``) concatenated over the
    chains, plus the run-level keys of the first chain. ``time_bias`` is added in
    the internal convention (offset - dt) for older plotting code.
    """
    chains = load_run(run_name)
    per_draw = (
        "lever",
        "CDOG_aug",
        "esv_bias",
        "dt",
        "drift_rate",
        "sigma_cm",
        "phi",
        "sigma_white_cm",
        "esv_common",
        "loglike",
        "logpost",
        "theta_samples",
    )
    pooled = {
        key: np.concatenate([chain[key] for chain in chains])
        for key in per_draw
        # sigma_white_cm exists only for "ar1_white" runs, esv_common only for
        # "common_windows" runs.
        if key in chains[0]
    }
    for key in (
        "param_names",
        "prior_center",
        "prior_sd",
        "offsets_s",
        "CDOG_reference",
        "config_json",
        "t_mid_s",
        "fixed_phi",
    ):
        pooled[key] = chains[0][key]
    pooled["time_bias"] = pooled["offsets_s"] - pooled["dt"]
    pooled["run_name"] = run_name
    return pooled


def stack_draws(chains, key="theta_samples"):
    """Draws as (n_chains, n_draws, ...) truncated to the shortest chain."""
    n_draws = min(chain[key].shape[0] for chain in chains)
    return np.stack([chain[key][:n_draws] for chain in chains])


def inference_data(chains):
    """ArviZ InferenceData of every sampled parameter and the log posterior.

    Each variable has dims (chain, draw), truncated to the shortest chain.
    """
    names = [str(name) for name in chains[0]["param_names"]]
    theta = stack_draws(chains)
    posterior = {name: theta[:, :, k] for k, name in enumerate(names)}
    posterior["logpost"] = stack_draws(chains, "logpost")
    return az.from_dict(posterior=posterior)


def diagnose(chains):
    """Per-parameter diagnostics rows: mean, sd, R-hat, bulk and tail ESS."""
    summary = az.summary(inference_data(chains), round_to="none")
    return [
        {
            "parameter": name,
            "mean": row["mean"],
            "sd": row["sd"],
            "rhat": row["r_hat"],
            "ess_bulk": row["ess_bulk"],
            "ess_tail": row["ess_tail"],
            "mcse_mean": row["mcse_mean"],
        }
        for name, row in summary.iterrows()
    ]


def plot_traces_and_autocorrelation(chains, out_path, max_lag=200, per_page=6):
    """Multi-page PDF of ArviZ trace and autocorrelation plots, per_page per page.

    Autocorrelation lags are in saved (thinned) draws.
    """
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    idata = inference_data(chains)
    names = list(idata.posterior.data_vars)
    thin = int(json.loads(str(chains[0]["config_json"]))["thin"])

    with PdfPages(out_path) as pdf:
        for start in range(0, len(names), per_page):
            block = names[start : start + per_page]
            axes = az.plot_trace(idata, var_names=block, figsize=(11, 2.0 * len(block)))
            fig = axes.ravel()[0].figure
            fig.supxlabel(f"saved draw (every {thin} iterations)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            axes = az.plot_autocorr(
                idata, var_names=block, max_lag=max_lag, combined=True
            )
            fig = np.ravel(axes)[0].figure
            fig.supxlabel(f"lag (saved draws, every {thin} iterations)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def write_csv(rows, path):
    """Write a list of dicts to a CSV file, columns from the first row."""
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_diagnostics(run_name, make_plots=True):
    """Print and save the diagnostics of a run under <run>/analysis/."""
    chains = load_run(run_name)
    out_dir = gps_output_path("MCMC_Chains", run_name, "analysis")
    out_dir.mkdir(exist_ok=True)

    print(
        f"Run {run_name}: {len(chains)} chains, "
        f"git {chains[0]['metadata']['git_commit'][:7]}"
    )
    for chain in chains:
        print(
            f"  {chain['path'].name}: "
            f"{int(chain['n_done'])}/{int(chain['n_total'])} it, "
            f"{chain['theta_samples'].shape[0]} saved draws, burn-in windows "
            f"{np.round(chain['window_acceptance'], 3).tolist()}, sampling acceptance "
            f"{float(chain['acceptance_rate_sampling']):.3f}"
        )

    rows = diagnose(chains)
    write_csv(rows, out_dir / "diagnostics.csv")
    failing = [
        row
        for row in rows
        if row["rhat"] > RHAT_LIMIT
        or min(row["ess_bulk"], row["ess_tail"]) < ESS_MINIMUM
    ]
    worst_rhat = max(rows, key=lambda row: row["rhat"])
    worst_ess = min(rows, key=lambda row: min(row["ess_bulk"], row["ess_tail"]))
    print(
        f"  max R-hat {worst_rhat['rhat']:.3f} ({worst_rhat['parameter']}); "
        f"min ESS {min(worst_ess['ess_bulk'], worst_ess['ess_tail']):.0f} "
        f"({worst_ess['parameter']})"
    )
    print(
        f"  {len(failing)} of {len(rows)} parameters fail R-hat < {RHAT_LIMIT} or "
        f"ESS > {ESS_MINIMUM}: {[row['parameter'] for row in failing][:10]}"
    )
    if make_plots:
        plot_traces_and_autocorrelation(chains, out_dir / "trace_autocorrelation.pdf")
    print(f"  wrote {out_dir}")
    return rows


if __name__ == "__main__":
    RUN_NAMES = [
        "ar1",
        "ar1_common15",
        "ar1_white",
        "ar1_white_common30",
        "iid",
    ]

    for run_name in RUN_NAMES:
        run_diagnostics(run_name)
