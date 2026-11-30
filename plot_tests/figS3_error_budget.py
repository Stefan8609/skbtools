"""Error budget of the realistic synthetic surveys: each error source alone.

Question: which error sources make the range residual, and which the position error?
Message: the residual is almost all the time-varying ESV correction δc(t); the
sources that move the DOG horizontally, a steady current and a lateral sound-speed
gradient, leave almost no residual, so a small residual does not mean an accurate
position. The final model cuts the horizontal error of δc(t) and of the gradient by
about two thirds, that of the current by only a third. Replaces Fig. B11 (residual
against GNSS and timing noise only).

Inputs: Realistic_Synthetic budget_all.csv (cells random_all and random_only_<source>,
Gauss-Newton with one dc per DOG, lever arm at the truth, 100 surveys x 3 DOGs) and
MCMC_Synthetic mcmc_ar1_common30_random_bermuda[_only_<source>]_laplace.csv (final
model, 200 surveys; each source added to the timing-noise and dropout floor), and
real_reference.csv (the real data through the same Gauss-Newton fit).
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import _figure_common as fc
import _style as st

NAME = "figS3_error_budget"
BUDGET_FILE = fc.SYNTHETIC_DIR / "budget_all.csv"
REAL_FILE = fc.SYNTHETIC_DIR / "real_reference.csv"
PRESET = "random"
# (budget group, label, final-model run suffix or None), drawn top to bottom after
# "All sources"; amplitudes are those of the "random" preset.
SOURCES = (
    ("dc_series", "δc(t) random walk, 0.023 m/s/√h", "only_dc_series"),
    ("current_steady", "Steady current, 3 cm/s", "only_current_steady"),
    ("dc_gradient", "Lateral δc gradient, 5 mm/s/km", "only_dc_gradient"),
    ("current_m2", "M2 tidal current, 2 cm/s", None),
    ("gnss_common", "GNSS common error, 2/2/5 cm", "only_gnss_common"),
    ("dc_sinusoid", "δc M2 oscillation, 10 mm/s", None),
    ("clock_drift", "Clock drift, 1 ppb", None),
    ("gnss_relative", "GNSS antenna misfit (real)", None),
    ("timing_noise", "Timing noise, 20 µs", None),
    ("transmit_delay", "Transmit delay, 30 µs", None),
    ("dropouts", "Dropped arrivals (real pattern)", None),
)
GN_COLOR = st.INK
FINAL_COLOR = "#D55E00"


def final_model_file(suffix):
    """Laplace summary CSV of the final model on the random preset ("" = all)."""
    tail = f"_{suffix}" if suffix else ""
    return fc.MCMC_SYNTHETIC_DIR / (
        f"mcmc_ar1_common30_{PRESET}_bermuda{tail}_laplace.csv"
    )


def rms_errors(rows):
    """Horizontal and vertical rms error (cm) over all surveys and DOGs."""
    horizontal = fc.horizontal_rms(rows["E_err_cm"], rows["N_err_cm"])
    return horizontal, float(np.sqrt(np.mean(rows["U_err_cm"] ** 2)))


def main():
    """Draw and save the figure."""
    st.apply()
    budget = pd.read_csv(BUDGET_FILE)
    budget = budget[(budget["failed"].fillna("") == "") & (budget["wrong_second"] == 0)]
    real = pd.read_csv(REAL_FILE)
    real = real[real["case"] == "lever_fixed"]

    # (label, budget cell, final-model suffix: "" the full preset, None no run)
    rows = [("All sources", f"{PRESET}_all", "")]
    rows += [(label, f"{PRESET}_only_{group}", run) for group, label, run in SOURCES]

    fig, axes = st.figure(st.DOUBLE_MM, 100.0, ncols=3, sharey=True)
    ax_r, ax_h, ax_u = axes
    for y, (label, cell, run) in enumerate(rows):
        cell_rows = budget[budget["cell"] == cell]
        residual = float(np.sqrt(np.mean(cell_rows["residual_rms_cm"] ** 2)))
        horizontal, vertical = rms_errors(cell_rows)
        ax_r.plot(residual, y, "o", color=GN_COLOR)
        ax_h.plot(horizontal, y, "o", color=GN_COLOR)
        ax_u.plot(vertical, y, "o", color=GN_COLOR)
        text = (
            f"{label}: GN residual {residual:.1f}, H {horizontal:.1f}, U {vertical:.1f}"
        )
        if run is not None:
            final = pd.read_csv(final_model_file(run))
            final_h, final_u = rms_errors(final)
            ax_h.plot(final_h, y, "D", mfc="none", mec=FINAL_COLOR, mew=1.2)
            ax_u.plot(final_u, y, "D", mfc="none", mec=FINAL_COLOR, mew=1.2)
            text += f"; final model H {final_h:.1f}, U {final_u:.1f}"
        print(text + " (cm)")
    low, high = real["residual_rms_cm"].min(), real["residual_rms_cm"].max()
    ax_r.axvspan(low, high, color=st.FAINT, lw=0, zorder=0)
    print(f"real data GN residual {low:.1f}-{high:.1f} cm (DOGs 1/3/4)")

    ax_r.set_yticks(range(len(rows)))
    ax_r.set_yticklabels([label for label, _, _ in rows])
    ax_r.set_ylim(len(rows) - 0.5, -0.5)
    for ax, xlabel, letter in (
        (ax_r, "Range residual rms (cm)", "a"),
        (ax_h, "Horizontal error rms (cm)", "b"),
        (ax_u, "Vertical error rms (cm)", "c"),
    ):
        ax.set_xlabel(xlabel)
        ax.set_xlim(left=0.0)
        ax.axhline(0.5, color=st.CONTEXT, lw=0.6)
        st.panel_letter(ax, letter, x_pt=-6.0 if ax is not ax_r else -110.0)
    fig.legend(
        [
            Line2D([], [], marker="o", color=GN_COLOR, ls="none"),
            Line2D([], [], marker="D", mfc="none", mec=FINAL_COLOR, mew=1.2, ls="none"),
            Line2D([], [], color=st.FAINT, lw=6),
        ],
        [
            "Paper's model (Gauss-Newton)",
            "Final model (MCMC)",
            "Real data, Gauss-Newton residual",
        ],
        loc="outside lower center",
        ncols=3,
    )
    st.save(fig, NAME)


if __name__ == "__main__":
    fc.require(BUDGET_FILE, REAL_FILE, final_model_file(""))
    main()
