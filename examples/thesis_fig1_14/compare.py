#!/usr/bin/env python3
"""Compare the device mode with thesis Fig. 1.14 b (eta_out map) and d (breakdown).

    python examples/thesis_fig1_14/compare.py examples/thesis_fig1_14/normative.yaml
    python examples/thesis_fig1_14/compare.py my.yaml --step 4 --outdir output/thesis

The stack must contain the two swept layers (names given by --etl, --htl). The
thesis classifies power by in-plane wavevector, so the k-space convention is used
(air = power into the glass inside the escape cone) unless --convention says
otherwise; --eta chooses how glass-to-air is treated in that case.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from microcavity import device as D                              # noqa: E402
from microcavity.stackfile import Stack, read_stack_file          # noqa: E402

THESIS_PARTS = ("air", "substrate", "absorption", "guided", "evanescent")


def load_digitized():
    rows = list(csv.DictReader(open(HERE / "digitized_fig1_14b.csv")))
    etl = np.array(sorted({float(r["ETL_ZnMgO_nm"]) for r in rows}))
    htl = np.array(sorted({float(r["HTL_TFB_nm"]) for r in rows}))
    eta = np.full((len(htl), len(etl)), np.nan)
    for r in rows:
        eta[np.searchsorted(htl, float(r["HTL_TFB_nm"])),
            np.searchsorted(etl, float(r["ETL_ZnMgO_nm"]))] = float(r["eta_out"])
    d = list(csv.DictReader(open(HERE / "digitized_fig1_14d.csv")))
    fig_d = {k: np.array([float(r[k]) for r in d]) for k in ("f_h", *THESIS_PARTS)}
    return etl, htl, eta, fig_d


def options_for(eta_mode):
    """kspace: no glass-air interface; fresnel: T_ga only; recycling: T_ga/(1-R R)."""
    if eta_mode == "kspace":
        return dict(convention="kspace")
    return dict(convention="modes", recycling=eta_mode == "recycling")


def model_map(stk, etl_name, htl_name, etl, htl, f_h=2 / 3, eta_mode="kspace",
              numerics=None):
    out = np.empty((len(htl), len(etl)))
    for j, h in enumerate(htl):
        for i, e in enumerate(etl):
            changed = stk.with_thickness({etl_name: e, htl_name: h})
            res = D.evaluate(changed, detail=False, numerics=numerics, **options_for(eta_mode))
            out[j, i] = D.combine(res, f_h)["eta_out"]
    return out


def breakdown(stk, f_h_values, eta_mode="kspace"):
    """Shares of F in the thesis's five classes (k-space convention)."""
    res = D.evaluate(stk, convention="kspace")
    air = None
    if eta_mode != "kspace":
        other = D.evaluate(stk, detail=False, **options_for(eta_mode))
    rows = []
    for f in f_h_values:
        c = D.combine(res, f)
        shares = {k: c[k] for k in THESIS_PARTS}
        shares["absorption"] = shares["absorption"] + c["back"]
        if eta_mode != "kspace":            # glass-air losses move to the substrate class
            air = D.combine(other, f)["eta_out"]
            shares["substrate"] += shares["air"] - air
            shares["air"] = air
        rows.append(shares)
    return {k: np.array([r[k] for r in rows]) for k in THESIS_PARTS}, res[0]["closure"]


def metrics(model, thesis, etl, htl, parts_model, parts_thesis):
    ok = np.isfinite(thesis)
    j, i = np.unravel_index(np.argmax(np.where(ok, model, -1)), model.shape)
    jt, it = np.unravel_index(np.nanargmax(thesis), thesis.shape)
    out = {"map_rms": float(np.sqrt(np.mean((model - thesis)[ok] ** 2))),
           "map_max_abs": float(np.max(np.abs(model - thesis)[ok])),
           "model_peak": float(model[j, i]), "model_peak_at": [float(etl[i]), float(htl[j])],
           "thesis_peak": float(thesis[jt, it]), "thesis_peak_at": [float(etl[it]), float(htl[jt])]}
    for k in THESIS_PARTS:
        out[f"d_{k}"] = [float(v) for v in parts_model[k]]
        out[f"d_{k}_thesis"] = [float(v) for v in parts_thesis[k]]
    diff = np.array([parts_model[k] - parts_thesis[k] for k in THESIS_PARTS])
    out["d_rms"] = float(np.sqrt(np.mean(diff ** 2)))
    out["d_max_abs"] = float(np.max(np.abs(diff)))
    return out


def run(stack_path, etl_name, htl_name, step, eta_mode, outdir, label=None):
    stk = Stack.from_mapping(read_stack_file(stack_path))
    etl, htl, thesis, fig_d = load_digitized()
    pick = lambda v: v[(np.round(v - v[0]) % step) == 0]
    etl_s, htl_s = pick(etl), pick(htl)
    thesis_s = thesis[np.ix_(np.isin(htl, htl_s), np.isin(etl, etl_s))]
    model = model_map(stk, etl_name, htl_name, etl_s, htl_s, eta_mode=eta_mode)
    # panel d is drawn at the thesis's optimum; use the model's own optimum
    j, i = np.unravel_index(np.argmax(model), model.shape)
    at = stk.with_thickness({etl_name: etl_s[i], htl_name: htl_s[j]})
    f_h = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    pick_d = [int(np.argmin(np.abs(fig_d["f_h"] - v))) for v in f_h]
    parts_model, closure = breakdown(at, f_h, eta_mode)
    parts_thesis = {k: fig_d[k][pick_d] for k in THESIS_PARTS}
    m = metrics(model, thesis_s, etl_s, htl_s, parts_model, parts_thesis)
    m.update(stack=str(stack_path), eta_mode=eta_mode, closure=closure, step_nm=step)
    print_report(m, f_h, label or Path(stack_path).name)
    if outdir:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(m, indent=1))
        with open(out / "model_map.csv", "w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["ETL_ZnMgO_nm", "HTL_TFB_nm", "eta_out_model", "eta_out_thesis"])
            for j, h in enumerate(htl_s):
                for i, e in enumerate(etl_s):
                    w.writerow([e, h, f"{model[j, i]:.5f}", f"{thesis_s[j, i]:.4f}"])
        grid = np.linspace(0, 1, 101)
        model_d, _ = breakdown(at, grid, eta_mode)
        with open(out / "breakdown_vs_fh.csv", "w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["f_h", *THESIS_PARTS])
            for n, f in enumerate(grid):
                w.writerow([f"{f:.2f}", *(f"{model_d[k][n]:.5f}" for k in THESIS_PARTS)])
        figure(etl_s, htl_s, model, thesis_s, grid, model_d, fig_d, m, label, out)
    return m


def print_report(m, f_h, label):
    print(f"\n=== {label}   (eta: {m['eta_mode']})")
    print(f"map: rms difference {m['map_rms']:.4f}, largest {m['map_max_abs']:.4f}")
    print(f"peak: model {m['model_peak']:.3f} at ZnMgO/TFB {m['model_peak_at'][0]:g}/"
          f"{m['model_peak_at'][1]:g} nm; thesis {m['thesis_peak']:.3f} at "
          f"{m['thesis_peak_at'][0]:g}/{m['thesis_peak_at'][1]:g} nm")
    print("breakdown at the model's optimum   (model / thesis)")
    print("  f_h   " + "".join(f"{k:>20s}" for k in THESIS_PARTS))
    for n, v in enumerate(f_h):
        print(f"  {v:.2f}  " + "".join(f"{m['d_' + k][n]:10.3f}/{m['d_' + k + '_thesis'][n]:<9.3f}"
                                       for k in THESIS_PARTS))
    print(f"  rms difference {m['d_rms']:.4f}, largest {m['d_max_abs']:.4f}; closure {m['closure']:.1e}")


def figure(etl, htl, model, thesis, grid, model_d, fig_d, m, label, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from microcavity.device_plots import BLUES, INK, MUTED, GRID, STYLE

    colours = {"air": "#257de0", "substrate": "#f47230", "absorption": "#6a4ce2",
               "guided": "#00b894", "evanescent": "#f2a600"}
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(15, 9))
        axes = [fig.add_subplot(2, 3, n) for n in (1, 2, 3)]
        levels = np.linspace(0.05, max(np.nanmax(thesis), np.max(model)) + 0.005, 15)
        for ax, z, title in ((axes[0], thesis, "Thesis Fig. 1.14b (digitized)"),
                             (axes[1], model, f"Model: {label}")):
            filled = ax.contourf(etl, htl, z, levels=levels, cmap=BLUES)
            ax.contour(etl, htl, z, levels=levels[1::2], colors=INK, linewidths=0.6)
            j, i = np.unravel_index(np.nanargmax(z), z.shape)
            ax.plot(etl[i], htl[j], "*", ms=13, color="#f47230", mec="white")
            ax.set(title=f"{title}\nmax {np.nanmax(z):.3f} at {etl[i]:g} / {htl[j]:g} nm",
                   xlabel="ETL (ZnMgO) thickness (nm)", ylabel="HTL (TFB) thickness (nm)")
        fig.colorbar(filled, ax=axes[:2], label="η_out at f_h = 2/3", shrink=0.9)
        diff = model - thesis
        lim = max(0.02, np.nanmax(np.abs(diff)))
        im = axes[2].contourf(etl, htl, diff, levels=np.linspace(-lim, lim, 17), cmap="RdBu_r")
        fig.colorbar(im, ax=axes[2], label="model − thesis", shrink=0.9)
        axes[2].set(title=f"Difference (rms {m['map_rms']:.3f})",
                    xlabel="ETL (ZnMgO) thickness (nm)", ylabel="HTL (TFB) thickness (nm)")

        ax = fig.add_subplot(2, 1, 2)
        base, tbase = np.zeros_like(grid), np.zeros_like(fig_d["f_h"])
        for k in THESIS_PARTS:
            top = base + model_d[k]
            ax.fill_between(grid, base, top, color=colours[k], alpha=0.85, ec="white",
                            lw=1, label=f"model: {k}")
            ttop = tbase + fig_d[k]
            ax.plot(fig_d["f_h"], ttop, color=INK, lw=1.4, ls="--",
                    label="thesis Fig. 1.14d (boundaries)" if k == "air" else None)
            base, tbase = top, ttop
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Horizontal-dipole fraction f_h",
               ylabel="Cumulative share of F",
               title=f"Breakdown at the model's optimum ({m['model_peak_at'][0]:g} / "
                     f"{m['model_peak_at'][1]:g} nm); rms difference {m['d_rms']:.3f}")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.grid(color=GRID, lw=0.5)
        fig.savefig(out / "compare_fig1_14.png", dpi=150, bbox_inches="tight")
    print("saved", out / "compare_fig1_14.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stack")
    ap.add_argument("--etl", default="ZnMgO")
    ap.add_argument("--htl", default="TFB")
    ap.add_argument("--step", type=int, default=4, help="map grid step in nm (multiple of 2)")
    ap.add_argument("--eta", choices=["kspace", "fresnel", "recycling"], default="kspace")
    ap.add_argument("--outdir")
    ap.add_argument("--label")
    a = ap.parse_args()
    if a.step % 2:
        ap.error("--step must be even (the digitized grid has a 2 nm step)")
    run(a.stack, a.etl, a.htl, a.step, a.eta, a.outdir, a.label)


if __name__ == "__main__":
    main()
