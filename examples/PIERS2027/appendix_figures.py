"""Figures of the PIERS 2027 appendix, drawn from the output of appendix_data.py.

    python examples/PIERS2027/appendix_figures.py [--only layers angle]

Writes output/PIERS2027/figures/*.png at print size (one column 8 cm, full width 16 cm).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "PIERS2027"
D = np.load(OUT / "appendix_data.npz")
N = json.loads((OUT / "appendix_numbers.json").read_text())

CM = 1 / 2.54
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOUR = dict(ETL="#257de0", EML="#f47230", HTL="#00b894", HIL="#f2a600", ITO="#ee7fac")
NAME = dict(ETL="ETL (ZnO)", EML="EML (QDs)", HTL="HTL (TFB)", HIL="HIL (PEDOT:PSS)", ITO="ITO")
ROLES = [str(r) for r in D["roles"]]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
# falling index in reds, rising in blues, the baseline in gray
CHANGE = {-0.2: "#b3282a", -0.1: "#ee8a8a", 0.0: "#8c8c8c", 0.1: "#84b9f3", 0.2: "#1757ac"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.4, "savefig.dpi": 400, "figure.constrained_layout.use": True})


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontsize=9, color=INK, pad=4)


def layer_lines(ax, x, y, roles=ROLES, **kw):
    for role in roles:
        ax.plot(x, y[ROLES.index(role)], color=COLOUR[role], label=NAME[role], **kw)


def top_legend(fig, ax, columns=5):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=columns, columnspacing=1.4, handletextpad=0.5)


def precision_line(ax, text="targeted precision, 0.5%", x=0.01, va="bottom", y=0.5):
    ax.axhline(y, color=MUTED, lw=1, ls=(0, (6, 4)), zorder=1)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 2 if va == "bottom" else -2),
                textcoords="offset points", va=va, fontsize=8, color=MUTED)


# --- figures ------------------------------------------------------------------------
def geometry():
    """Flat photodiode array above the pixel: the symbols of Section 2."""
    fig, ax = plt.subplots(figsize=(9.6 * CM, 4.1 * CM))
    ax.axis("off")
    h, p, j = 2.0, 0.62, 4
    ax.add_patch(Rectangle((-3.1, -0.42), 6.2, 0.34, fc="#e9eef4", ec=MUTED, lw=0.6))
    ax.add_patch(Rectangle((-0.22, -0.08), 0.44, 0.08, fc="#dc3c3d", ec="none"))
    ax.text(3.2, -0.25, "QLED", va="center", fontsize=8.5)
    ax.plot([-2.75, 2.75], [h + 0.14] * 2, color=MUTED, lw=3, solid_capstyle="butt")
    for i in range(-4, 5):
        ax.add_patch(Rectangle((i * p - 0.16, h), 0.32, 0.11, fc=COLOUR["ETL"], ec="none"))
        ax.plot([0, i * p], [0, h], color="#dc3c3d", lw=0.5, alpha=0.35)
    ax.text(2.88, h + 0.1, "photodiodes\n(parallel plane)", va="center", fontsize=8.5)
    ax.plot([0, 0], [0, h], color=MUTED, lw=0.8, ls=(0, (5, 3)))
    ax.plot([0, j * p], [0, h], color="#dc3c3d", lw=1.4)
    arc = np.linspace(np.pi / 2, np.arctan2(h, j * p), 40)
    ax.plot(0.72 * np.cos(arc), 0.72 * np.sin(arc), color=INK, lw=0.8)
    ax.text(0.36, 0.80, r"$\theta$", fontsize=10)
    ax.text(1.62, 1.02, r"$R=h/\cos\theta$", fontsize=9, ha="left")
    arrow = dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0)
    ax.annotate("", (-2.95, 0), (-2.95, h), arrowprops=arrow)
    ax.text(-3.1, h / 2, r"$h$", ha="right", va="center", fontsize=10)
    ax.annotate("", (0, h + 0.42), (j * p, h + 0.42), arrowprops=arrow)
    ax.text(j * p / 2, h + 0.5, r"$r=h\,\tan\theta$", ha="center", fontsize=9)
    ax.annotate("", (-3 * p, h + 0.42), (-2 * p, h + 0.42), arrowprops=arrow)
    ax.text(-2.5 * p, h + 0.56, r"$p$", ha="center", fontsize=10)
    ax.set(xlim=(-3.5, 4.75), ylim=(-0.5, h + 0.95), aspect="equal")
    return fig


def layers():
    """The stack, the shift of the half-intensity angle and the smallest index change."""
    order = ["ETL", "EML", "HTL", "HIL", "ITO"]
    info = {"ETL": "84 nm, n = 1.60", "EML": "15 nm, n = 1.80", "HTL": "36 nm, n = 1.70",
            "HIL": "35 nm, n = 1.50", "ITO": "100 nm, n = 1.785"}
    fig, (stack, a, b) = plt.subplots(1, 3, figsize=(16 * CM, 5.9 * CM), width_ratios=[1.0, 1.25, 1.1], sharey=True)
    y = np.arange(len(order))[::-1]
    stack.axis("off")
    for yi, role in zip(y, order):
        emits = role == "EML"
        stack.add_patch(Rectangle((0, yi - 0.47), 1, 0.94, fc="#fbe0d3" if emits else "#f3f3f3", ec="none"))
        stack.text(0.5, yi + 0.2, NAME[role], ha="center", va="center", fontsize=9)
        stack.text(0.5, yi - 0.23, info[role], ha="center", va="center", fontsize=8, color=MUTED)
    stack.text(0.5, 4.72, "Al cathode", ha="center", va="center", fontsize=8.5, color=MUTED)
    stack.text(0.5, -0.72, "glass, air (light exits here)", ha="center", va="center", fontsize=8.5, color=MUTED)
    stack.set(xlim=(0, 1), ylim=(-0.95, 4.95))
    shift = [N["per_001"][r]["half_angle_deg"] for r in order]
    least = [N["per_001"][r]["dn_for_precision_half_angle"] for r in order]
    for ax, values, form in ((a, shift, "{:+.2f}°"), (b, least, "{:.3f}")):
        ax.barh(y, values, height=0.5, color=COLOUR["ETL"])
        ax.axvline(0, color=MUTED, lw=0.8)
        for yi, v in zip(y, values):
            ax.annotate(form.format(v).replace("-", "\u2212"), (v, yi), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.spines["left"].set_visible(False)
    a.set(xlim=(-0.19, 0.37), xlabel=r"shift of $\theta_{1/2}$ for $\Delta n=+0.01$ (degrees)")
    b.set(xlim=(0, 0.125), xlabel=r"smallest resolvable $\Delta n$ at 0.5% precision")
    panel(a, "a")
    panel(b, "b")
    return fig


def angle():
    """Baseline pattern, and the change of the pattern at every angle."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 5.8 * CM), width_ratios=[1, 1.35])
    th, half = D["theta"], N["baseline"]["half_intensity_angle_deg"]
    a.plot(th, np.cos(np.radians(th)), color="#9c9c9c", lw=1.2)
    a.plot(th, D["base"], color=INK)
    a.text(44, 0.80, "Lambertian", fontsize=8.5, color=MUTED)
    a.text(17, 0.72, "this stack", fontsize=8.5)
    a.plot([0, half, half], [0.5, 0.5, 0], color=MUTED, lw=0.8, ls=(0, (6, 4)))
    a.plot([half], [0.5], "o", ms=5, color=INK, mec="white", mew=0.8)
    a.annotate(rf"$\theta_{{1/2}}={half:.1f}°$", (half, 0.5), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    a.set(xlim=(0, 90), ylim=(0, 1.03), xlabel=r"angle in air $\theta$ (degrees)", ylabel=r"$\rho(\theta)=I(\theta)/I(0)$",
          xticks=range(0, 91, 15))
    layer_lines(b, th, 100 * D["slope"])
    for role, at, up in (("ETL", 50, 3), ("HTL", 53, 3), ("EML", 51, 3), ("HIL", 22, -10), ("ITO", 67, -10)):
        b.annotate(role, (at, 100 * D["slope"][ROLES.index(role)][2 * at]), xytext=(0, up), textcoords="offset points",
                   ha="center", fontsize=8)
    b.axhline(0, color=MUTED, lw=0.6)
    precision_line(b)
    b.set(xlim=(0, 90), ylim=(-0.3, 0.66), xlabel=r"angle in air $\theta$ (degrees)", xticks=range(0, 91, 15),
          ylabel="change of $\\rho$ (% of $I(0)$)\nfor $\\Delta n=+0.01$")
    panel(a, "a")
    panel(b, "b")
    top_legend(fig, b)
    return fig


def degeneracy():
    """Map of the pattern change over the ETL and HTL indices, and the cancellation."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 7.2 * CM), width_ratios=[1.12, 1])
    x, y, z = D["map_etl"], D["map_htl"], 100 * D["map_worst"].T
    im = a.pcolormesh(x, y, z, cmap=BLUES, vmin=0, vmax=4, shading="gouraud", rasterized=True)
    lines = a.contour(x, y, z, levels=[0.15, 0.5, 1, 2], colors=[INK], linewidths=[0.8, 1.6, 0.6, 0.6])
    a.clabel(lines, fmt=lambda v: f"{v:g}%", fontsize=8, inline_spacing=2,
             manual=[(-0.012, 0.03), (0.0, 0.03), (0.018, 0.03)])
    a.plot([0], [0], "o", ms=5, color=INK, mec="white", mew=0.8)
    a.plot([0.02], [-0.03], "D", ms=5.5, color="#f47230", mec="white", mew=0.8)
    note = dict(textcoords="offset points", fontsize=8, va="center", bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9),
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=3))
    a.annotate("baseline", (0, 0), xytext=(-62, -14), **note)
    a.annotate("0.15% contour", (-0.0172, 0.0238), xytext=(-29, -25), ha="center", **note)
    a.annotate("ETL +0.02,\nHTL \u22120.03", (0.02, -0.03), xytext=(-66, -8), **note)
    ticks = [-0.04, -0.02, 0, 0.02, 0.04]
    a.set(xlabel=r"$\Delta n$ of the ETL", ylabel=r"$\Delta n$ of the HTL", xticks=ticks, yticks=ticks, aspect="equal")
    a.grid(False)
    bar = fig.colorbar(im, ax=a, shrink=0.9, pad=0.02, ticks=range(5), extend="max")
    bar.set_label(r"largest change of $\rho$ (% of $I(0)$)")
    bar.outline.set_visible(False)
    th, change = D["pair_theta"], dict(zip(map(str, D["pair_names"]), 100 * D["pair_change"]))
    b.axhspan(-0.5, 0.5, color="#f0f0f0", lw=0)
    b.axhline(0, color=MUTED, lw=0.6)
    b.plot(th, change["+0.02/+0.00"], color=COLOUR["ETL"])
    b.plot(th, change["+0.00/-0.03"], color=COLOUR["HTL"])
    b.plot(th, change["+0.02/-0.03"], color=INK, lw=2)
    b.text(47, 1.13, "ETL +0.02", fontsize=8.5, ha="center")
    b.text(50, -1.24, "HTL \u22120.03", fontsize=8.5, ha="center")
    b.text(52, -0.27, "both together", fontsize=8.5, ha="center")
    b.text(1.5, -0.46, "\u00b10.5%", fontsize=8, color=MUTED)
    b.set(xlim=(0, 90), ylim=(-1.4, 1.4), xticks=range(0, 91, 15), xlabel=r"angle in air $\theta$ (degrees)",
          ylabel=r"change of $\rho$ (% of $I(0)$)")
    panel(a, "a")
    panel(b, "b")
    return fig


def trajectories():
    """Synthetic records: independent fits against the path selected by dynamic programming."""
    scenarios = [("ETL_only", "only the ETL index rises"), ("compensating", "ETL rises, HTL falls")]
    fig, axes = plt.subplots(2, 2, figsize=(16 * CM, 8.4 * CM), sharex=True, sharey="col")
    for i, (row, (key, title)) in enumerate(zip(axes, scenarios)):
        get = lambda what: D[f"example_{key}_{what}"]
        for j, (ax, role) in enumerate(zip(row, ("ETL", "HTL"))):
            ax.fill_between(D["times"], get("low")[:, j], get("high")[:, j], color=COLOUR[role], alpha=0.16, lw=0,
                            label="values allowed by data and constraints")
            ax.plot(D["times"], get("independent")[:, j], "o", ms=3, color="#9c9c9c", label="independent fits")
            ax.plot(D["times"], get("path")[:, j], color=COLOUR[role], lw=2, label="dynamic programming")
            ax.plot(D["times"], get("truth")[:, j], color=INK, lw=1.2, ls=(0, (5, 3)), label="true index")
            ax.set_ylabel(f"index of the {role}")
            panel(ax, "abcd"[2 * i + j])
            ax.set_title(title, fontsize=8.5, color=MUTED, pad=4)
    axes[0, 0].set(xlim=(0, 1), ylim=(1.49, 1.76))
    axes[0, 1].set(ylim=(1.54, 1.81))
    for ax in axes[1]:
        ax.set_xlabel("time / length of the record")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles[0] = Rectangle((0, 0), 1, 1, fc="#d9d9d9", ec="none")
    fig.legend(handles, labels, loc="outside upper center", ncols=4, columnspacing=1.4, handletextpad=0.5)
    return fig


def finite():
    """Half-intensity angle and outcoupling efficiency over a wide range of index changes."""
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6.6 * CM))
    x = np.insert(D["dn"], 6, 0.0)
    for ax, j, factor, letter, label in ((axes[0], 0, 1, "a", r"half-intensity angle $\theta_{1/2}$ (degrees)"),
                                         (axes[1], 1, 100, "b", r"outcoupling efficiency $\eta_\mathrm{out}$ (%)")):
        start = list(N["baseline"].values())[j]
        y = factor * np.insert(D["oat_metrics"][:, :, j], 6, start, axis=1)
        layer_lines(ax, x, y, marker="o", ms=3.5, mec="white", mew=0.5)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set(xlabel=r"index change $\Delta n$ of one layer", ylabel=label, xlim=(-0.21, 0.21))
        panel(ax, letter)
    top_legend(fig, axes[0])
    return fig


def absorption():
    """Effect of the imaginary part k."""
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6.4 * CM))
    for ax, j, factor, letter, label in ((axes[0], 1, 100, "a", r"outcoupling efficiency $\eta_\mathrm{out}$ (%)"),
                                         (axes[1], 0, 1, "b", r"half-intensity angle $\theta_{1/2}$ (degrees)")):
        start = factor * list(N["baseline"].values())[j]
        for i, role in enumerate(("ETL", "HTL", "HIL")):
            ax.plot(np.r_[0, D["k"]], np.r_[start, factor * D["k_metrics"][i, :, j]], color=COLOUR[role], label=NAME[role],
                    marker="o", ms=3.5, mec="white", mew=0.5)
        ax.set(xlabel=r"extinction coefficient $k$ of one layer", ylabel=label, xlim=(0, 0.051))
        panel(ax, letter)
    axes[0].set_ylim(0, 36)
    axes[1].set_ylim(55, 58)
    top_legend(fig, axes[0])
    return fig


def polar():
    """Polar patterns for a strong change of the ETL index (left) and of the HTL index (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 5.4 * CM), subplot_kw=dict(projection="polar"))
    fig.set_layout_engine("none")
    th = np.radians(np.r_[-D["theta"][:0:-1], D["theta"]])
    for ax, role, letter in zip(axes, ("ETL", "HTL"), "ab"):
        ax.plot(th, np.cos(th), color="#c8c8c8", lw=1.2, ls=(0, (5, 3)), label="Lambertian")
        for d, colour in CHANGE.items():
            y = D["base"] if d == 0 else D["oat"][ROLES.index(role), list(D["dn"]).index(d)]
            ax.plot(th, np.r_[y[:0:-1], y], color=colour, lw=1.4,
                    label="baseline" if d == 0 else rf"$\Delta n={d:+.1f}$".replace("-", "\u2212"))
        ax.set(theta_zero_location="N", theta_direction=-1, thetamin=-90, thetamax=90, rmax=1.05, rticks=[0.5, 1.0])
        ax.set_thetagrids(range(-90, 91, 30))
        ax.tick_params(pad=1)
    for ax, left, role, letter in zip(axes, (0.7, 8.7), ("ETL", "HTL"), "ab"):
        ax.set_position([left / 16, -0.9 / 5.4, 6.6 / 16, 6.6 / 5.4])    # the half circle fills half of this square
        fig.text((left - 0.5) / 16, 4.2 / 5.4, f"({letter}) {NAME[role]}", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=6, columnspacing=1.4, handletextpad=0.5)
    return fig


def robustness():
    """The local sensitivities if the ETL had another index or thickness."""
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6.8 * CM), sharey=True)
    n = len(D["etl_index"])
    for ax, x, rows, at, letter, label in (
            (axes[0], D["etl_index"], slice(0, n), 1.6, "a", "assumed refractive index of the ETL"),
            (axes[1], D["etl_thickness"], slice(n, None), 84, "b", "assumed thickness of the ETL (nm)")):
        layer_lines(ax, x, D["robust_angle"][rows].T, marker="o", ms=3.5, mec="white", mew=0.5)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.axvline(at, color=MUTED, lw=1, ls=(0, (6, 4)), zorder=1)
        ax.annotate("this stack", (at, 0.46), xytext=(3, 0), textcoords="offset points", fontsize=8, color=MUTED, va="top")
        ax.set(xlabel=label, ylim=(-0.27, 0.47))
        panel(ax, letter)
    axes[0].set_ylabel(r"shift of $\theta_{1/2}$ for $\Delta n=+0.01$ (degrees)")
    top_legend(fig, axes[0])
    return fig


def multiples():
    """Change of the whole pattern for finite index changes, one panel per layer."""
    roles = ["ETL", "HTL", "EML", "HIL"]
    fig, axes = plt.subplots(1, 4, figsize=(16 * CM, 6.0 * CM), sharex=True, sharey=True)
    for ax, role, letter in zip(axes, roles, "abcd"):
        ax.axhline(0, color=MUTED, lw=0.6)
        for d, colour in CHANGE.items():
            if d:
                ax.plot(D["theta"], 100 * (D["oat"][ROLES.index(role), list(D["dn"]).index(d)] - D["base"]), color=colour,
                        label=rf"$\Delta n={d:+.1f}$".replace("-", "\u2212"))
        ax.set(xlim=(0, 90), xticks=[0, 30, 60, 90])
        ax.set_title(f"({letter}) {NAME[role]}", loc="left", fontsize=8.5, pad=4)
    axes[0].set_ylabel(r"change of $\rho$ (% of $I(0)$)")
    fig.supxlabel(r"angle in air $\theta$ (degrees)", fontsize=9)
    top_legend(fig, axes[0], 4)
    return fig


FIGURES = [geometry, layers, angle, degeneracy, trajectories, finite, absorption, polar, robustness, multiples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=[f.__name__ for f in FIGURES])
    args = ap.parse_args()
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        if args.only and draw.__name__ not in args.only:
            continue
        fig = draw()
        fig.savefig(folder / f"{draw.__name__}.png")
        plt.close(fig)
        print(folder / f"{draw.__name__}.png")


if __name__ == "__main__":
    main()
