"""Lever arm estimated from each DOG alone and from all three together.

Question: does each DOG on its own give the same lever arm?
Message: fitted one DOG at a time with the final model, the lever arms agree to
4 cm horizontally and 17 cm vertically, close to the joint estimate; the submitted
Table 1 levers of the single DOGs spread by 59-93 cm. The per-DOG spread is still
several times the 1-2 cm half-width of each 95 % interval.

Input: MCMC runs ar1_common30_dog{1,3,4} (one DOG each) and the final joint run.
"""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import _figure_common as fc
import _style as st

NAME = "fig09_lever_per_dog"
PER_DOG_RUNS = {dog: f"ar1_common30_dog{dog}" for dog in st.DOGS}
# Submitted Table 1 lever arms (m, body frame), from the Gauss-Newton fits.
SUBMITTED_TABLE1_LEVER_M = {
    1: (-12.77, 9.58, -12.07),
    3: (-12.89, 9.45, -12.28),
    4: (-13.36, 8.65, -12.95),
    "joint": (-12.87, 9.44, -13.36),
}
INTERVAL_PROBABILITY = 0.95
PRIOR_COLOR = "0.6"


def lever_prior(pooled):
    """Prior centre and sd (3,) m of the lever arm of a pooled run."""
    names = list(pooled["param_names"])
    index = [names.index(f"lever_{axis}") for axis in "xyz"]
    return pooled["prior_center"][index], pooled["prior_sd"][index]


def main():
    """Draw and save the figure."""
    st.apply()
    joint = fc.pooled_run(fc.FINAL_RUN)
    prior_center, prior_sd = lever_prior(joint)
    draws = {}
    for dog, run in PER_DOG_RUNS.items():
        pooled = fc.pooled_run(run)
        center, sd = lever_prior(pooled)
        if not (np.allclose(center, prior_center) and np.allclose(sd, prior_sd)):
            raise ValueError(f"lever prior of {run} differs from {fc.FINAL_RUN}'s")
        draws[dog] = pooled["lever"]
    draws["joint"] = joint["lever"]

    rows = list(draws)
    means = np.array([draws[dog].mean(axis=0) for dog in st.DOGS])
    spread_cm = np.ptp(means, axis=0) * 100.0
    table1 = np.array([SUBMITTED_TABLE1_LEVER_M[dog] for dog in st.DOGS])
    table1_spread_cm = np.ptp(table1, axis=0) * 100.0

    fig, axes = st.figure(st.DOUBLE_MM, 72.0, ncols=3, sharey=True)
    for k, ax in enumerate(axes):
        for sd_factor, alpha in ((2.0, 0.10), (1.0, 0.18)):
            ax.axvspan(
                prior_center[k] - sd_factor * prior_sd[k],
                prior_center[k] + sd_factor * prior_sd[k],
                color=PRIOR_COLOR,
                alpha=alpha,
                lw=0,
                zorder=0,
            )
        for y, row in enumerate(rows):
            if row == "joint":
                color, marker = st.INK, "D"
            else:
                color, marker = st.DOG[row]["color"], st.DOG[row]["marker"]
            mean, low, high = fc.central_interval(
                draws[row][:, k], INTERVAL_PROBABILITY
            )
            ax.plot([low, high], [y, y], color=color, lw=1.6, zorder=2)
            ax.plot(mean, y, marker=marker, color=color, mec="k", mew=0.4, zorder=3)
            ax.plot(
                SUBMITTED_TABLE1_LEVER_M[row][k],
                y + 0.28,
                marker=marker,
                mfc="none",
                mec=color,
                mew=1.0,
                ls="none",
                zorder=3,
            )
            print(
                f"{row} {'xyz'[k]}: {mean:.3f} m, 95 % [{low:.3f}, {high:.3f}], "
                f"Table 1 {SUBMITTED_TABLE1_LEVER_M[row][k]:.2f}"
            )
        shown = np.concatenate(
            [
                np.ravel([fc.central_interval(draws[r][:, k])[1:] for r in rows]),
                [SUBMITTED_TABLE1_LEVER_M[r][k] for r in rows],
            ]
        )
        pad = 0.12 * np.ptp(shown)
        ax.set_xlim(shown.min() - pad, shown.max() + pad)
        ax.set_xlabel(f"Lever arm {fc.LEVER_LABELS[k]} (m)")
        ax.set_title(
            f"DOG spread {spread_cm[k]:.0f} cm (Table 1: {table1_spread_cm[k]:.0f} cm)"
        )
        ax.grid(axis="y", visible=False)
        st.panel_letter(ax, "abc"[k], x_pt=-6.0 if k else -28.0)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([st.DOG[dog]["label"] for dog in st.DOGS] + ["Joint"])
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    fig.legend(
        handles=[
            Line2D([], [], color="0.3", marker="o", mec="k", lw=1.6),
            Line2D([], [], color="0.3", marker="o", mfc="none", ls="none"),
            Patch(color=PRIOR_COLOR, alpha=0.28, lw=0),
            Patch(color=PRIOR_COLOR, alpha=0.10, lw=0),
        ],
        labels=[
            f"Posterior mean and {100 * INTERVAL_PROBABILITY:.0f} % interval",
            "Submitted Table 1",
            "Prior ±1 sd",
            "Prior ±2 sd",
        ],
        loc="outside lower center",
        ncols=4,
    )
    print("spread of per-DOG posterior means (cm)", np.round(spread_cm, 1))
    print("spread of Table 1 per-DOG levers (cm)", np.round(table1_spread_cm, 1))
    st.save(fig, NAME)


if __name__ == "__main__":
    fc.require(*(fc.CHAINS_DIR / run for run in PER_DOG_RUNS.values()))
    main()
