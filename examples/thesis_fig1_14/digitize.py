#!/usr/bin/env python3
"""Digitize Fig. 1.14 b and d of the thesis from the embedded image of PDF page 47.

    pdfimages -png -f 47 -l 47 thesis.pdf fig      # gives fig-000.png (1259 x 1125)
    python digitize.py fig-000.png

Pixel positions of the axes and colour bar were measured on that image (tick
marks found automatically, see the constants). Writes digitized_fig1_14b.csv and
digitized_fig1_14d.csv next to this file.
"""
import csv
import sys
from pathlib import Path

import matplotlib.image as mi
import numpy as np

HERE = Path(__file__).resolve().parent

# panel b: tick columns/rows of the axes and the colour bar (0.059 bottom, 0.349 top)
B_XTICKS = ([728, 805, 882, 959, 1036, 1113], [25, 50, 75, 100, 125, 150])   # ZnMgO nm
B_YTICKS = ([129, 206, 283, 360, 437], [125, 100, 75, 50, 25])               # TFB nm
B_BAR_X, B_BAR_TOP, B_BAR_BOTTOM = 1149, 60.5, 475.5
B_BAR_RANGE = (0.059, 0.349)
# panel d: inward major ticks; f_h 0 -> 1, fraction 0 -> 1
D_X = (668.5, 1203.8)
D_Y = (1047.0, 616.0)
D_CLASSES = {"air": (255, 97, 125), "substrate": (16, 74, 156), "absorption": (250, 255, 170),
             "guided": (255, 99, 248), "evanescent": (74, 194, 211),
             "white": (255, 255, 255), "black": (0, 0, 0)}
D_ORDER = ["air", "substrate", "absorption", "guided", "evanescent", "white"]


def panel_b(im, grid):
    ax, bx = np.polyfit(B_XTICKS[1], B_XTICKS[0], 1)
    ay, by = np.polyfit(B_YTICKS[1], B_YTICKS[0], 1)
    rows = np.arange(int(B_BAR_TOP + 0.5), int(B_BAR_BOTTOM + 0.5))
    bar = im[rows, B_BAR_X - 6:B_BAR_X + 7].mean(axis=1)
    lo, hi = B_BAR_RANGE
    values = lo + (B_BAR_BOTTOM - rows) / (B_BAR_BOTTOM - B_BAR_TOP) * (hi - lo)
    out, misfit = np.full((len(grid), len(grid)), np.nan), []
    for j, tfb in enumerate(grid):
        for i, etl in enumerate(grid):
            x, y = int(round(ax * etl + bx)), int(round(ay * tfb + by))
            patch = im[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3)
            sat = patch.max(axis=1) - patch.min(axis=1)
            ok = patch[(patch.sum(axis=1) > 200) & (sat > 60)]  # no contour lines or white
            if len(ok):
                d = ((ok[:, None, :] - bar[None]) ** 2).sum(axis=2)
                out[j, i] = np.median(values[d.argmin(axis=1)])
                misfit.append(np.sqrt(np.median(d.min(axis=1))))
    return out, np.array(misfit)


def panel_d(im):
    names = list(D_CLASSES)
    ref = np.array([D_CLASSES[k] for k in names], float)
    sub = im[600:1047, 672:1201]
    lab = ((sub[:, :, None, :] - ref[None, None]) ** 2).sum(axis=3).argmin(axis=2)
    fits = {}
    for lower, upper in zip(D_ORDER[:-1], D_ORDER[1:]):
        xs, ys = [], []
        for c in range(lab.shape[1]):
            col = lab[:, c]
            below = np.convolve(col == names.index(lower), np.ones(4), "full")[3:]
            above = np.convolve(col == names.index(upper), np.ones(4), "full")[:len(col)]
            for gap in range(4):         # a boundary may be blurred over up to 3 rows
                hit = np.nonzero((above[:len(col) - gap - 1] == 4) & (below[gap + 1:] == 4))[0]
                if len(hit):
                    if len(hit) == 1:
                        xs.append(c + 672)
                        ys.append(600 + hit[0] + (gap + 1) / 2 + 0.5)
                    break
        fh = (np.array(xs) - D_X[0]) / (D_X[1] - D_X[0])
        top = (D_Y[0] - np.array(ys)) / (D_Y[0] - D_Y[1])
        keep = np.ones(len(fh), bool)
        for _ in range(4):               # polynomial fit with outlier rejection
            p = np.polyfit(fh[keep], top[keep], 4)
            res = top - np.polyval(p, fh)
            keep = np.abs(res) < max(3 * np.std(res[keep]), 0.004)
        fits[lower] = (p, len(xs), float(np.std(res[keep])))
    return fits


def main(path):
    im = (mi.imread(path)[..., :3] * 255).astype(float)
    if im.shape[:2] != (1125, 1259):
        raise SystemExit(f"expected the 1259 x 1125 image of page 47, got {im.shape[1]} x {im.shape[0]}")
    grid = np.arange(12, 149, 2.0)
    eta, misfit = panel_b(im, grid)
    with open(HERE / "digitized_fig1_14b.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["ETL_ZnMgO_nm", "HTL_TFB_nm", "eta_out"])
        for j, tfb in enumerate(grid):
            for i, etl in enumerate(grid):
                w.writerow([etl, tfb, f"{eta[j, i]:.4f}"])
    j, i = np.unravel_index(np.nanargmax(eta), eta.shape)
    print(f"b: {np.isfinite(eta).sum()} points; colour misfit median {np.median(misfit):.1f} "
          f"(RGB units); maximum {eta[j, i]:.3f} at ZnMgO {grid[i]:g}, TFB {grid[j]:g} nm")
    fits = panel_d(im)
    f_h = np.linspace(0, 1, 101)
    tops = np.array([np.polyval(fits[k][0], f_h) for k in D_ORDER[:-1]])
    shares = np.diff(np.vstack([np.zeros_like(f_h), tops]), axis=0)
    with open(HERE / "digitized_fig1_14d.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["f_h", *D_ORDER[:-1]])
        for n, v in enumerate(f_h):
            w.writerow([f"{v:.2f}", *(f"{s:.4f}" for s in shares[:, n])])
    for k in D_ORDER[:-1]:
        print(f"d: top of {k:10s} {fits[k][1]} columns, scatter {fits[k][2]:.4f}")
    for v in (0, 2 / 3, 1):
        n = int(round(100 * v))
        print(f"d: f_h {v:.3f}: " + ", ".join(f"{k} {shares[m, n]:.3f}"
                                              for m, k in enumerate(D_ORDER[:-1])))


if __name__ == "__main__":
    main(sys.argv[1])
