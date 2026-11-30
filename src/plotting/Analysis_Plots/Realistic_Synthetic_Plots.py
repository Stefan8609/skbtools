"""Range residual of each realistic synthetic knob alone, against time and azimuth.

``obstacle_figure`` generates DOG 3 with one knob on at a time (no inversion) and
plots observed minus modelled range at the true parameters. Run from the repository
root with PYTHONPATH=src.
"""

import matplotlib.pyplot as plt
import numpy as np

from Inversion_Workflow.Forward_Model.Calculate_Times_Bias import (
    calculateTimesRayTracing_Bias_Real,
)
from Inversion_Workflow.Forward_Model.Find_Transponder import findTransponder
from Inversion_Workflow.Synthetic import Realistic_Synthetic as rs
from Inversion_Workflow.Synthetic import Realistic_Synthetic_Ensemble as ens
from plotting import paper_style

C = paper_style.RANGE_SOUND_SPEED_MPS
GLORYS = ens.OCEAN_MODELS["glorys"]
OBSTACLES = {
    "Observed common δc(t)": {"dc_series": "observed"},
    "Random-walk δc(t), 0.023 m/s/√h": {
        "dc_series": "random_walk",
        "dc_random_walk_mps_per_sqrt_h": 0.023,
    },
    "δc gradient, GLORYS": {"dc_gradient_mps_per_km": GLORYS["dc_gradient_mps_per_km"]},
    "Current, GLORYS": {"current_mps": GLORYS["current_mps"]},
    "Clock drift, 1 ppb": {"drift_rate_s_per_s": 1e-9},
    "Transmit delay, 30 µs": {"transmit_delay_s": 30e-6},
    "GNSS common mode, 2/2/5 cm": {"gnss_common_sd_m": (0.02, 0.02, 0.05)},
    "GNSS antenna misfit (real)": {"gnss_relative": "real_misfit"},
}


def residual_at_truth_cm(knobs, DOG_num, seed, tables):
    """Observed minus modelled range (cm) at the true parameters, per GPS epoch.

    The clock offset is removed with the true value only; drift and transmit delay
    stay in the residual, because the inversion has to absorb them.
    """
    knobs = {**knobs, "offset_s": 1991.0}
    CDOG_data, CDOG, GPS_Coordinates, GPS_data, _, truth = rs.realistic_synthetic(
        DOG_num, knobs, seed, *tables
    )
    observed = CDOG_data[:, 0] + CDOG_data[:, 1] - GPS_data - knobs["offset_s"]
    transponder = findTransponder(GPS_Coordinates, rs.GPS1_TO_OTHERS, truth["lever"])
    modelled, _ = calculateTimesRayTracing_Bias_Real(CDOG, transponder, 0.0, *tables)
    to_enu = rs.enu_rotation()
    line = (transponder - CDOG) @ to_enu.T
    azimuth = np.degrees(np.arctan2(line[:, 0], line[:, 1])) % 360
    hours = paper_style.hours_since_start(GPS_data)
    return hours, azimuth, (observed - modelled) * C * 100


def obstacle_figure(DOG_num=3, seed=0):
    """Per-obstacle residual at the truth vs time and azimuth (supplementary)."""
    paper_style.apply()
    tables = ens.load_table(ens.GENERATION_TABLE)
    n = len(OBSTACLES)
    fig, axes = paper_style.figure(
        "double", 24.0 * n, nrows=n, ncols=2, sharex="col", squeeze=False
    )
    style = paper_style.DOG_STYLE[DOG_num]
    for row, (label, knobs) in enumerate(OBSTACLES.items()):
        hours, azimuth, residual = residual_at_truth_cm(knobs, DOG_num, seed, tables)
        for ax, x in zip(axes[row], (hours, azimuth), strict=True):
            points = ax.scatter(x, residual, s=0.3, color=style["color"], lw=0)
            paper_style.rasterize_dense(points, len(x))
            ax.axhline(0.0, color="0.6", lw=0.5)
        axes[row, 0].set_ylabel("cm")
        axes[row, 0].set_title(label, loc="left")
    axes[-1, 0].set_xlabel(paper_style.TIME_LABEL)
    axes[-1, 0].set_xlim(*paper_style.TIME_LIMITS_H)
    axes[-1, 1].set_xlabel(f"Azimuth of the ship from {style['label']} (deg)")
    axes[-1, 1].set_xlim(0, 360)
    return fig


if __name__ == "__main__":
    figure = obstacle_figure()
    print(paper_style.save(figure, "fig_realistic_obstacles"))
    plt.close(figure)
