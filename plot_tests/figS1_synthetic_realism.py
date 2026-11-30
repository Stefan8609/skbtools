"""Are the realistic synthetic residuals like the real ones?

Question: do the realistic synthetic surveys reproduce the size and time structure of
the real range residuals?
Message: fitted with the same Gauss-Newton model, the synthetic residuals have the
real size (11-17 cm), the same slow, hour-long excursions and the same lag-1
correlation near 0.95; the submitted synthetics (Fig. B10) had 5-13 cm of nearly
white residual. The
error budget and coverage drawn from them therefore rest on realistic errors.

Inputs: Realistic_Synthetic coverage_all.csv and coverage/<cell>_seed*.npz (cell
random_lever_fixed: residual rms, lag-1 correlation and 15-min binned residual of
each survey) and real_reference.{csv,npz} (the real data through the same fit, lever
arm at the final posterior mean).
"""

import warnings

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import _figure_common as fc
import _style as st

NAME = "figS1_synthetic_realism"
CELL = "random_lever_fixed"
COVERAGE_FILE = fc.SYNTHETIC_DIR / "coverage_all.csv"
REAL_CSV = fc.SYNTHETIC_DIR / "real_reference.csv"
REAL_NPZ = fc.SYNTHETIC_DIR / "real_reference.npz"
BIN_EDGES_H = np.arange(0.0, 17.25, 0.25)  # Realistic_Synthetic_Ensemble time bins
BAND_PERCENTILES = (5.0, 95.0)
SYNTHETIC_COLOR = "#56B4E9"
SUBMITTED_RMS_CM = (4.67, 8.08, 13.35)  # submitted Fig. B10 residual sds, cm
RMS_EDGES_CM = np.arange(0.0, 40.5, 1.0)
PHI_EDGES = np.arange(0.70, 1.0001, 0.005)


def synthetic_binned_residuals(seeds, dog):
    """(n_seeds, n_bins) binned residuals (cm) of one DOG over synthetic surveys."""
    return np.array(
        [
            np.load(fc.SYNTHETIC_DIR / "coverage" / f"{CELL}_seed{seed:04d}.npz")[
                f"DOG{dog}_residual_by_time_cm"
            ]
            for seed in seeds
        ]
    )


def main():
    """Draw and save the figure."""
    st.apply()
    coverage = pd.read_csv(COVERAGE_FILE)
    rows = coverage[(coverage["cell"] == CELL) & (coverage["failed"].fillna("") == "")]
    real = pd.read_csv(REAL_CSV)
    real = real[real["case"] == "lever_fixed"].set_index("DOG")
    real_binned = np.load(REAL_NPZ)
    centers = 0.5 * (BIN_EDGES_H[:-1] + BIN_EDGES_H[1:])

    fig, axes = st.figure(
        st.DOUBLE_MM,
        125.0,
        nrows=2,
        ncols=3,
        height_ratios=(1.0, 0.9),
    )
    for k, dog in enumerate(st.DOGS):
        ax = axes[0, k]
        seeds = sorted(rows.loc[rows["DOG"] == dog, "seed"].unique())
        binned = synthetic_binned_residuals(seeds, dog)
        with warnings.catch_warnings():  # bins with no pairs (DOG 4 gaps) stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high = np.nanpercentile(binned, BAND_PERCENTILES, axis=0)
        ax.fill_between(centers, low, high, color=SYNTHETIC_COLOR, alpha=0.45, lw=0)
        ax.plot(centers, binned[0], color=SYNTHETIC_COLOR, lw=0.9)
        ax.plot(centers, real_binned[f"lever_fixed_DOG{dog}_by_time"], color=st.INK)
        ax.axhline(0.0, color=st.CONTEXT, lw=0.6)
        ax.set_xlim(*st.TIME_LIMITS_H)
        ax.set_xticks(st.TIME_TICKS_H[::2])
        ax.set_ylim(-60.0, 60.0)
        ax.set_xlabel(st.TIME_LABEL)
        if k == 0:
            ax.set_ylabel("15-min mean residual $\\epsilon$ (cm)")
        else:
            ax.tick_params(labelleft=False)
        ax.text(0.03, 0.95, st.DOG[dog]["label"], transform=ax.transAxes, va="top")
        st.panel_letter(ax, "abc"[k], x_pt=-28.0 if k == 0 else -6.0)

    ax_rms = axes[1, 0]
    ax_phi = axes[1, 1]
    axes[1, 2].remove()
    for dog in st.DOGS:
        d = rows[rows["DOG"] == dog]
        color = st.DOG[dog]["color"]
        ax_rms.hist(d["residual_rms_cm"], RMS_EDGES_CM, histtype="step", color=color)
        ax_phi.hist(d["residual_phi_1s"], PHI_EDGES, histtype="step", color=color)
        for ax, column in ((ax_rms, "residual_rms_cm"), (ax_phi, "residual_phi_1s")):
            ax.axvline(real.loc[dog, column], color=color, lw=1.6, ls="--")
        print(
            f"DOG {dog}: synthetic rms median {d['residual_rms_cm'].median():.1f} cm "
            f"(5-95 % {np.percentile(d['residual_rms_cm'], 5):.1f}-"
            f"{np.percentile(d['residual_rms_cm'], 95):.1f}), real "
            f"{real.loc[dog, 'residual_rms_cm']:.1f}; lag-1 median "
            f"{d['residual_phi_1s'].median():.3f}, real "
            f"{real.loc[dog, 'residual_phi_1s']:.3f}"
        )
    for value in SUBMITTED_RMS_CM:
        ax_rms.axvline(value, color=st.CONTEXT, lw=1.0, ls=":")
    ax_rms.set_xlabel("Residual rms $c\\sigma_\\epsilon$ (cm)")
    ax_rms.set_ylabel("Synthetic surveys")
    ax_phi.set_xlabel("Lag-1 (1 s) correlation of the residuals")
    ax_phi.tick_params(labelleft=False)
    st.panel_letter(ax_rms, "d")
    st.panel_letter(ax_phi, "e", x_pt=-6.0)

    handles = [
        Line2D([], [], color=st.INK),
        Patch(color=SYNTHETIC_COLOR, alpha=0.45, lw=0),
        Line2D([], [], color=SYNTHETIC_COLOR, lw=0.9),
    ]
    labels = [
        "Real data",
        f"Synthetic surveys, {BAND_PERCENTILES[0]:.0f}-{BAND_PERCENTILES[1]:.0f} %",
        "One synthetic survey",
    ]
    for dog in st.DOGS:
        handles.append(Line2D([], [], color=st.DOG[dog]["color"]))
        labels.append(f"{st.DOG[dog]['label']}: synthetic (line), real (dashed)")
    handles.append(Line2D([], [], color=st.CONTEXT, ls=":"))
    labels.append("Submitted synthetics (Fig. B10)")
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.835, 0.27),
        ncols=1,
    )
    st.save(fig, NAME)


if __name__ == "__main__":
    fc.require(COVERAGE_FILE, REAL_CSV, REAL_NPZ)
    main()
