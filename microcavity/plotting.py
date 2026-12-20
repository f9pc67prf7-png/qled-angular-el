"""Figures styled after the paper."""
import matplotlib.pyplot as plt
import numpy as np

STYLE = {"font.family": "monospace", "font.size": 10}

# Where the paper prints its contour labels: (thickness, position). Each label
# snaps to the nearest contour, so they remain usable after parameter changes.
LABELS = {
    7: [(0.21, 0.78), (0.70, 0.22), (0.70, 0.95), (1.19, 0.96), (1.19, 0.55),
        (0.41, 0.12)],
    8: [(0.21, 0.88), (0.74, 0.20), (0.75, 0.92), (1.27, 0.95), (0.41, 0.17)],
    9: [(0.08, 0.93), (0.55, 0.94), (1.07, 0.95), (0.68, 0.53), (1.60, 0.55),
        (1.65, 0.25), (0.28, 0.34), (0.20, 0.20)],
    10: [(0.18, 0.80), (0.74, 0.22), (0.74, 0.92), (1.26, 0.95), (0.22, 0.25)],
}


def _levels(data, step):
    return np.arange(1, int(np.nanmax(data) / step) + 1) * step


def contour_figure(x, y, z, levels, positions, dashed_below=None, title=""):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4.4))
        levels = np.round(np.asarray(levels), 6)
        styles = ["dashed" if dashed_below and v < dashed_below - 1e-9 else "solid"
                  for v in levels]
        cs = ax.contour(x, y, z, levels=levels, colors="black",
                        linewidths=0.8, linestyles=styles)
        inside = [(a, b) for a, b in positions if x[0] <= a <= x[-1]]
        if inside and any(len(path.vertices) for path in cs.get_paths()):
            ax.clabel(cs, fmt="%.2f", fontsize=9, manual=inside)
        ax.set_xticks(np.arange(0.25, x[-1] + 1e-9, 0.25))
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.xaxis.set_major_formatter("{x:.2f}")
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.set_xlabel(r"Scaled thickness $n_e d_e/\lambda$")
        ax.set_ylabel(r"Relative position $z_-/d_e$")
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
    return fig


def make_contour(number, data):
    x, y = data["x"], data["y"]
    key, title = {
        7: ("P0", "Fig. 7: perpendicular emission (1/sr)"),
        8: ("E", "Fig. 8: emission into n+"),
        9: ("F", "Fig. 9: total power F"),
        10: ("E_rad", "Fig. 10: emission into n+, radiative decay"),
    }[number]
    z = data[key]
    if number == 9:
        levels = np.concatenate([np.arange(0.5, 2.01, 0.1), [5.0]])
    else:
        levels = _levels(z, 0.01 if number == 7 else 0.05)
    return contour_figure(x, y, z, levels, LABELS[number],
                          dashed_below=1.0 if number == 9 else None, title=title)


def angular_figure(res):
    with plt.rc_context({"font.family": "sans-serif", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(5, 3.6))
        lossless = bool(res["modes"])
        for pol in ("TM", "TE"):
            ax.plot(res["alpha"], res[pol], "k", lw=1, label=pol,
                    ls=":" if lossless and pol == "TM" else "-")
        if lossless:     # the paper's text positions do not apply
            ax.legend(frameon=False, loc="upper left")
        else:
            for text, xy in (("TM", (3, 0.08)), ("TE", (27, 0.43)), ("TE", (126, 1.35)),
                             ("TM", (152, 1.30)), ("TE", (158, 0.17))):
                ax.text(*xy, text)
        ax.set(xlim=(0, 180), ylim=(0, 2), xticks=range(0, 181, 30),
               yticks=[0, 0.5, 1, 1.5, 2],
               xlabel=r"Angle $\alpha_e$ in emitting layer [degrees]",
               ylabel=r"Angular depend. $P(\alpha_e)/F$ [1/sr]")
        ax.spines[["top", "right"]].set_visible(False)
        title = f"Fig. 11 (F = {res['F']:.3f})"
        if res["modes"]:
            # a guided mode is a standing wave: show it at alpha and 180 - alpha
            right = ax.twinx()
            for pol, angle, power in res["modes"]:
                a = [angle, 180 - angle]
                right.vlines(a, 0, power, colors="C3", linestyles="--", lw=1)
                right.plot(a, [power] * 2, "^", color="C3", ms=5)
                right.text(180 - angle + 2, power, pol, color="C3")
            right.set_ylim(0, 1.15 * max(m[2] for m in res["modes"]) or 1)
            right.set_ylabel("Guided-mode power / F (dashed)", color="C3")
            right.spines["top"].set_visible(False)
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
    return fig
