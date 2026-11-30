"""Position errors of realistic synthetic surveys against their formal uncertainty.

Question: does the stated uncertainty of a DOG position describe its actual error?
Message: on synthetic surveys with realistic errors, the paper's Gauss-Newton model
misses the truth by about 30 cm horizontally and 0.8 m vertically, the final model
by about 15 and 20-30 cm, while both state uncertainties of a few cm: the formal
95 % regions contain the truth in only a small fraction of surveys. The posterior
width is precision, not accuracy. Replaces Figs. B8/B9.

Inputs: Realistic_Synthetic coverage_all.csv (cell random_lever_fixed: Gauss-Newton,
one dc per DOG, lever arm at the truth, AR(1)-inflated formal sd) and MCMC_Synthetic
mcmc_ar1_common30_random_bermuda_laplace.csv (final model, posterior sd), both on the
Bermuda track with the "random" preset.
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import _figure_common as fc
import _style as st

NAME = "figS2_synthetic_accuracy"
GN_FILE = fc.SYNTHETIC_DIR / "coverage_all.csv"
GN_CELL = "random_lever_fixed"
FINAL_FILE = fc.MCMC_SYNTHETIC_DIR / "mcmc_ar1_common30_random_bermuda_laplace.csv"
LIMIT_CM = 95.0  # horizontal axes, both rows
U_EDGES_CM = np.arange(-280.0, 281.0, 10.0)
PROBABILITY = 0.95
CHI2_2D_95 = fc.chi2_radius_squared(PROBABILITY, dof=2)


def load():
    """Rows (seed, DOG) with E/N/U errors and sds (cm) for each model."""
    gn = pd.read_csv(GN_FILE)
    gn = gn[(gn["cell"] == GN_CELL) & (gn["failed"].fillna("") == "")]
    gn = gn[gn["wrong_second"] == 0]
    gn = gn.rename(columns={f"{c}_sd_ar1_cm": f"{c}_sd_cm" for c in "ENU"})
    final = pd.read_csv(FINAL_FILE)
    return {
        "Paper's model (Gauss-Newton)": gn,
        "Final model (MCMC, common δc(t), AR(1))": final,
    }


def horizontal_coverage(rows):
    """Fraction of surveys whose E, N error lies in its own formal 95 % ellipse."""
    z2 = (rows["E_err_cm"] / rows["E_sd_cm"]) ** 2 + (
        rows["N_err_cm"] / rows["N_sd_cm"]
    ) ** 2
    return float(np.mean(z2 <= CHI2_2D_95))


def main():
    """Draw and save the figure."""
    st.apply()
    models = load()
    fig, axes = st.figure(
        st.DOUBLE_MM, 150.0, nrows=2, ncols=2, width_ratios=(1.0, 1.25)
    )
    for row, (label, rows) in enumerate(models.items()):
        ax_h, ax_u = axes[row]
        for dog in st.DOGS:
            d = rows[rows["DOG"] == dog]
            ax_h.scatter(
                d["E_err_cm"],
                d["N_err_cm"],
                s=4,
                marker=st.DOG[dog]["marker"],
                color=st.DOG[dog]["color"],
                alpha=0.45,
                linewidths=0,
            )
            ax_u.hist(
                d["U_err_cm"].clip(U_EDGES_CM[0], U_EDGES_CM[-1]),
                bins=U_EDGES_CM,
                histtype="step",
                color=st.DOG[dog]["color"],
                lw=1.2,
            )
        # Typical formal region: the median sd over surveys and DOGs.
        sd_e, sd_n, sd_u = (rows[f"{c}_sd_cm"].median() for c in "ENU")
        ellipse = fc.ellipse_points([0.0, 0.0], np.diag([sd_e**2, sd_n**2]), 0.95)
        h_cover = horizontal_coverage(rows)
        u_cover = fc.coverage_fraction(rows["U_err_cm"], rows["U_sd_cm"], PROBABILITY)
        ax_h.fill(*ellipse.T, color=st.INK, zorder=3)
        ax_h.axhline(0.0, color=st.CONTEXT, lw=0.6, zorder=1)
        ax_h.axvline(0.0, color=st.CONTEXT, lw=0.6, zorder=1)
        ax_h.set_xlim(-LIMIT_CM, LIMIT_CM)
        ax_h.set_ylim(-LIMIT_CM, LIMIT_CM)
        ax_h.set_aspect("equal")
        ax_h.set_xlabel("East error (cm)")
        ax_h.set_ylabel("North error (cm)")
        ax_u.axvspan(-1.96 * sd_u, 1.96 * sd_u, color=st.FAINT, lw=0, zorder=0)
        ax_u.axvline(0.0, color=st.CONTEXT, lw=0.6)
        ax_u.set_xlim(U_EDGES_CM[0], U_EDGES_CM[-1])
        ax_u.set_xlabel("Vertical error (cm)")
        ax_u.set_ylabel("Surveys")
        ax_h.legend(
            [Patch(color=st.INK)],
            [f"Formal 95 % region,\nholds the truth in {100 * h_cover:.0f} %"],
            loc="lower left",
        )
        ax_u.legend(
            [Patch(color=st.FAINT)],
            [f"Formal 95 % interval,\nholds the truth in {100 * u_cover:.0f} %"],
            loc="upper left",
        )
        ax_h.set_title(label, loc="left")
        st.panel_letter(ax_h, "ac"[row])
        st.panel_letter(ax_u, "bd"[row])
        h_rms = fc.horizontal_rms(rows["E_err_cm"], rows["N_err_cm"])
        u_rms = np.sqrt(np.mean(rows["U_err_cm"] ** 2))
        clipped = int(np.sum(np.abs(rows["U_err_cm"]) > U_EDGES_CM[-1]))
        print(
            f"{label}: {len(rows)} surveys x DOGs, horizontal rms {h_rms:.1f} cm, "
            f"U rms {u_rms:.1f} cm; median sd E/N/U "
            f"{sd_e:.2f}/{sd_n:.2f}/{sd_u:.2f} cm; 95 % coverage horizontal "
            f"{h_cover:.3f}, U {u_cover:.3f}; "
            f"{clipped} U errors beyond the axis, piled in the end bins"
        )
    fig.legend(
        [
            Line2D([], [], marker=st.DOG[dog]["marker"], color=st.DOG[dog]["color"])
            for dog in st.DOGS
        ],
        [st.DOG[dog]["label"] for dog in st.DOGS],
        loc="outside lower center",
        ncols=3,
    )
    st.save(fig, NAME)


if __name__ == "__main__":
    fc.require(GN_FILE, FINAL_FILE)
    main()
