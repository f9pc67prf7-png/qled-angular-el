"""Figures of the device mode (the CSV files hold the same numbers)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
# fixed colour per destination, so a missing part never repaints the others
PART_STYLE = (("air", "Air", BLUE), ("substrate", "Substrate", ORANGE),
              ("absorption", "Absorption", "#6a4ce2"),
              ("waveguide", "Waveguide", "#00b894"), ("guided", "Guided", "#00b894"),
              ("spp_abs", "SPP + absorption", "#f2a600"),
              ("evanescent", "Evanescent", "#f2a600"),
              ("back", "Back side", "#ee7fac"))
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
STYLE = {"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
         "axes.spines.top": False, "axes.spines.right": False,
         "legend.frameon": False, "lines.linewidth": 2}


def angular_figure(theta_deg, te, tm, total, eta):
    """Air-side pattern: absolute against Lambertians, and normalised shape."""
    cos = np.cos(np.radians(theta_deg))
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
        left.plot(theta_deg, total, color=INK, label="Total")
        left.plot(theta_deg, te, color=BLUE, label="TE")
        left.plot(theta_deg, tm, color=ORANGE, label="TM")
        left.plot(theta_deg, eta * cos / np.pi, color=MUTED, ls="--", lw=1.2,
                  label="Lambertian, same total power")
        left.set(ylabel="Intensity per generated power (1/sr)", title="Absolute")
        norm = total[0] if total[0] > 0 else 1.0
        right.plot(theta_deg, total / norm, color=INK, label="Total")
        right.plot(theta_deg, te / norm, color=BLUE, label="TE")
        right.plot(theta_deg, tm / norm, color=ORANGE, label="TM")
        right.plot(theta_deg, cos, color=MUTED, ls="--", lw=1.2, label="Lambertian")
        right.set(ylabel="Intensity / total at 0°", title="Normalised")
        for ax in (left, right):
            ax.set(xlabel="Angle in air from the normal (°)", xlim=(0, 90),
                   xticks=range(0, 91, 15))
            ax.set_ylim(bottom=0)
            ax.grid(color=GRID, lw=0.6)
            ax.legend()
        fig.tight_layout()
    return fig


def thickness_figure(sweep, nominal=None):
    """Contour map of eta_out against two layer thicknesses."""
    x, y, z = sweep["x"], sweep["y"], 100 * sweep["eta_out"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        filled = ax.contourf(x, y, z, levels=14, cmap=BLUES)
        lines = ax.contour(x, y, z, levels=filled.levels[1::2], colors=INK, linewidths=0.7)
        ax.clabel(lines, fmt="%g%%", fontsize=8)
        fig.colorbar(filled, ax=ax, label="Out-coupling efficiency into air (%)")
        j, i = np.unravel_index(np.argmax(z), z.shape)
        ax.plot(x[i], y[j], "*", ms=14, color=ORANGE, mec="white", clip_on=False,
                label=f"maximum {z[j, i]:.1f}% at {x[i]:g} / {y[j]:g} nm")
        if nominal and x[0] <= nominal[0] <= x[-1] and y[0] <= nominal[1] <= y[-1]:
            ax.plot(*nominal, "o", ms=8, color="white", mec=INK, clip_on=False,
                    label=f"stack as given: {nominal[0]:g} / {nominal[1]:g} nm")
        ax.set(xlabel=f"{sweep['x_layer']} thickness (nm)",
               ylabel=f"{sweep['y_layer']} thickness (nm)",
               title=f"η_out, f_h = {sweep['f_h']:.3g}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=9)
        fig.tight_layout()
    return fig


def fh_figure(sweep, reference=None):
    """eta_out against f_h, and the stacked breakdown of F."""
    f = sweep["f_h"]
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        eta = 100 * sweep["eta_out"]
        left.plot(f, eta, color=BLUE, label="this calculation")
        if reference:
            left.plot([p["f_h"] for p in reference], [100 * p["eta_out"] for p in reference],
                      "D", ms=8, color="white", mec=INK, mew=1.5, ls="none", clip_on=False,
                      label=reference[0].get("label", "reference"))
        left.set(ylabel="Out-coupling efficiency into air (%)", title="η_out")
        left.set_ylim(bottom=0)
        left.grid(color=GRID, lw=0.6)
        left.legend()

        shown = [(k, name, colour) for k, name, colour in PART_STYLE
                 if k in sweep and np.max(sweep[k]) > 5e-4]
        base = np.zeros_like(f)
        for key, name, colour in shown:
            top = base + 100 * sweep[key]
            right.fill_between(f, base, top, color=colour, ec="white", lw=1.5, label=name)
            middle = len(f) // 2
            if top[middle] - base[middle] > 6:          # label bands that have room
                right.text(0.5, (top[middle] + base[middle]) / 2, name, ha="center",
                           va="center", color="#0b0b0b", fontsize=9)
            base = top
        right.set(ylabel="Share of total dipole power F (%)", title="Breakdown",
                  ylim=(0, 100))
        right.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
        for ax in (left, right):
            ax.set(xlabel="Horizontal-dipole fraction f_h", xlim=(0, 1))
        fig.tight_layout()
    return fig
