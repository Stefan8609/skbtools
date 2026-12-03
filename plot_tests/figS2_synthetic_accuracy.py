"""Position errors of DOG 3 over realistic synthetic surveys, for two models.

Question: how far from the truth does a survey with realistic errors put a DOG?
Message: the paper's Gauss-Newton model scatters by about 17 cm east, 8 cm north
and 74 cm up; the final model by about 6, 5 and 17 cm. Both are offset about 15 cm
to the north-west (Gauss-Newton 15 W, 17 N; final model 11 W, 10 N), the shift of
the steady current and lateral gradient, which no survey sees in its residuals.
Replaces Figs. B8/B9.

Inputs: Realistic_Synthetic coverage_all.csv (cell random_lever_fixed: Gauss-Newton,
one dc per DOG, lever arm at the truth) and MCMC_Synthetic
mcmc_ar1_common30_random_bermuda_laplace.csv (final model; each error is the mean
of draws from the Laplace approximation, i.e. the posterior mode, minus the truth),
both on the Bermuda track with the "random" preset. One row per survey and DOG.
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import _figure_common as fc
import _style as st

NAME = "figS2_synthetic_accuracy"
GN_FILE = fc.SYNTHETIC_DIR / "coverage_all.csv"
GN_CELL = "random_lever_fixed"
FINAL_FILE = fc.MCMC_SYNTHETIC_DIR / "mcmc_ar1_common30_random_bermuda_laplace.csv"
DOG = 3
HORIZONTAL_LIMIT_CM = 100.0  # east and north, both rows
HORIZONTAL_TICKS_CM = np.arange(-75.0, 76.0, 25.0)
U_EDGES_CM = np.arange(-300.0, 301.0, 10.0)
U_TICKS_CM = np.arange(-200.0, 201.0, 100.0)
PROBABILITY = 0.95  # of the error ellipse
POINT_ALPHA = 0.5


def load():
    """Rows of DOG 3, one per survey, with E/N/U errors (cm), for each model."""
    gn = pd.read_csv(GN_FILE)
    gn = gn[(gn["cell"] == GN_CELL) & (gn["failed"].fillna("") == "")]
    gn = gn[gn["wrong_second"] == 0]
    final = pd.read_csv(FINAL_FILE)
    return {
        "Gauss-Newton": gn[gn["DOG"] == DOG],
        "Laplace Posterior Approximation": final[final["DOG"] == DOG],
    }


def mean_std_text(name, errors_cm):
    """Text "name mean, std" (cm, sample std) of one error component."""
    mean, std = np.mean(errors_cm), np.std(errors_cm, ddof=1)
    return f"{name} mean {fc.signed(mean, '+.1f')} cm, std {std:.1f} cm"


def main():
    """Draw and save the figure."""
    st.apply()
    models = load()
    fig, axes = st.figure(
        st.DOUBLE_MM, 150.0, nrows=2, ncols=2, width_ratios=(1.0, 1.25)
    )
    for row, (label, rows) in enumerate(models.items()):
        ax_h, ax_u = axes[row]
        east, north, up = (rows[f"{c}_err_cm"].to_numpy() for c in "ENU")
        if np.any(np.abs(up) > U_EDGES_CM[-1]):
            raise ValueError(f"{label}: vertical errors beyond the histogram axis")
        surveys = f"{st.DOG[DOG]['label']}, {len(rows)} surveys"

        ax_h.scatter(
            east, north, s=6, color=st.DATA_BLUE, alpha=POINT_ALPHA, linewidths=0
        )
        ellipse = fc.ellipse_points(
            [east.mean(), north.mean()], np.cov(east, north), PROBABILITY
        )
        ax_h.plot(*ellipse.T, color=st.INK, lw=1.2)
        ax_h.plot(east.mean(), north.mean(), "+", color=st.INK, ms=6, mew=1.2)
        ax_h.set_xlim(-HORIZONTAL_LIMIT_CM, HORIZONTAL_LIMIT_CM)
        ax_h.set_ylim(-HORIZONTAL_LIMIT_CM, HORIZONTAL_LIMIT_CM)
        ax_h.set_xticks(HORIZONTAL_TICKS_CM)
        ax_h.set_yticks(HORIZONTAL_TICKS_CM)
        ax_h.set_aspect("equal")
        ax_h.set_xlabel("East error (cm)")
        ax_h.set_ylabel("North error (cm)")
        ax_h.text(
            0.03,
            0.97,
            "\n".join([mean_std_text("E", east), mean_std_text("N", north)]),
            transform=ax_h.transAxes,
            va="top",
        )
        ax_h.legend(
            [Line2D([], [], color=st.INK, lw=1.2)],
            ["95 % error ellipse, + mean"],
            loc="lower left",
        )

        ax_u.hist(up, bins=U_EDGES_CM, color=st.DATA_BLUE, alpha=0.5)
        ax_u.axvline(up.mean(), color=st.INK, lw=1.2)
        ax_u.set_xlim(U_EDGES_CM[0], U_EDGES_CM[-1])
        ax_u.set_xticks(U_TICKS_CM)
        ax_u.set_xlabel("Vertical error (cm)")
        ax_u.set_ylabel("Survey Count")
        ax_u.text(
            0.03,
            0.97,
            "\n".join([surveys, *mean_std_text("U", up).split(", ")]),
            transform=ax_u.transAxes,
            va="top",
        )
        ax_h.set_title(label, loc="left")
        st.panel_letter(ax_h, "ac"[row])
        st.panel_letter(ax_u, "bd"[row])
        print(
            f"{label}: {surveys}; {mean_std_text('E', east)}; "
            f"{mean_std_text('N', north)}; {mean_std_text('U', up)}; "
            f"E-N correlation {fc.correlation(east, north):+.2f}"
        )
    # Same count axis for both models, so the two histograms compare directly.
    top = max(ax.get_ylim()[1] for ax in axes[:, 1])
    for ax in axes[:, 1]:
        ax.set_ylim(0.0, top)
    st.save(fig, NAME)


if __name__ == "__main__":
    fc.require(GN_FILE, FINAL_FILE)
    main()
