"""Command line of option 3: `python main.py --mode sensitivity`.

    python main.py --mode sensitivity                 # batch: one-at-a-time sweeps
    python main.py --mode sensitivity --serve         # interactive app (8000) + prompt app (8001)
"""
import argparse
from pathlib import Path

import numpy as np

from . import sensitivity as S
from . import workbook as W

EXAMPLES = """examples:
  python main.py --mode sensitivity
  python main.py --mode sensitivity --deltas -0.3 -0.15 0 0.15 0.3 --fh 0.8
  python main.py --mode sensitivity --serve
  python main.py --mode sensitivity --serve --port 8000 --prompt-port 8001 --tfb-port 8002
  python main.py --mode sensitivity --tfb           # TFB oxidation figures only
"""


def build_parser():
    ap = argparse.ArgumentParser(prog="main.py --mode sensitivity", epilog=EXAMPLES,
                                 allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description="Sensitivity of the angular emission (Archer Figs. "
                                             "5e, 5f, 6b) to the refractive indices of ETL, "
                                             "EML, HTL and HIL.")
    ap.add_argument("--stack", help="baseline stack (default: calibrated thesis Fig. 1.14 stack)")
    ap.add_argument("--fh", type=float, default=2 / 3, help="horizontal-dipole fraction")
    ap.add_argument("--deltas", type=float, nargs="+", default=[-0.2, -0.1, 0.0, 0.1, 0.2],
                    help="changes of n applied to one layer at a time")
    ap.add_argument("--peak", type=float, default=S.EMITTER["peak_nm"], help="emitter peak (nm)")
    ap.add_argument("--fwhm", type=float, default=S.EMITTER["fwhm_nm"], help="emitter FWHM (nm)")
    ap.add_argument("--outdir", default=str(W.FOLDER), help="figures folder")
    ap.add_argument("--serve", action="store_true", help="start the two web apps")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prompt-port", type=int, default=8001)
    ap.add_argument("--no-prompt-app", action="store_true", help="do not start the prompt app")
    ap.add_argument("--tfb-port", type=int, default=8002, help="TFB oxidation page")
    ap.add_argument("--no-tfb-app", action="store_true", help="do not start the TFB oxidation page")
    ap.add_argument("--tfb-file", help="TFB n,k spreadsheet (default: examples/TFB_oxidation/...)")
    ap.add_argument("--tfb", action="store_true",
                    help="batch: compute the TFB oxidation figures and workbook sheets, no web apps")
    return ap


def batch(args):
    out = Path(args.outdir) / "batch"
    out.mkdir(parents=True, exist_ok=True)
    base_stk = S.load_baseline(args.stack)
    kw = dict(f_h=args.fh, peak_nm=args.peak, fwhm_nm=args.fwhm)
    note = (f"emitter Gaussian {args.peak:g} nm / FWHM {args.fwhm:g} nm; f_h {args.fh:.3f}; "
            "n,k constant over wavelength")
    base = S.compute(base_stk, **kw)
    W.save_run(base, "BASE", "batch", note)
    print("baseline:", {k: round(v, 4) for k, v in base["metrics"].items()})
    summary_rows, sens_rows = [], []
    for role in S.ROLES:
        n0 = base["indices"][role][0]
        states, results = [], []
        for colour, d in zip(S.COLOURS, sorted(args.deltas)):
            n = round(n0 + d, 4)
            r = base if d == 0 else S.compute(S.with_indices(base_stk, {role: n}), **kw)
            run_id = f"OAT-{role}-n{n:.2f}"
            W.save_run(r, run_id, "batch", note)
            label = f"n = {n:.2f}" + (" (baseline)" if d == 0 else "")
            states.append((label, r, colour))
            results.append((n, r))
            summary_rows.append((role, n, r["metrics"]))
            print(f"  {run_id}: eta {r['metrics']['eta_out_air']:.4f}, "
                  f"I60/I0 {r['metrics']['I60_over_I0']:.3f}, "
                  f"peak shift {r['metrics']['peak_shift_0_60_nm']:+.2f} nm")
        name = S.ROLE_NAMES[role]
        figs = {
            f"{role}_fig6b_angular.png": S.fig_6b(states, f"Fig. 6b: {name}, n varied"),
            f"{role}_fig6b_polar.png": S.fig_polar(states, f"Polar (Mischok Fig. 3e,f style): {name}"),
            f"{role}_fig5e_spectra.png": S.fig_spectra_grid(states, S.ANGLES_5E,
                                                           f"Fig. 5e angles: {name}, n varied"),
            f"{role}_fig5f_spectra.png": S.fig_spectra_grid(states, S.ANGLES_5F,
                                                           f"Fig. 5f angles: {name}, n varied"),
        }
        for fname, fig in figs.items():
            fig.savefig(out / fname, dpi=150, bbox_inches="tight")
        # sensitivity: least-squares slope of each metric per +0.1 in n
        ns = np.array([n for n, _ in results])
        for key in W.HEADERS["runs"][13:]:
            ys = np.array([r["metrics"][key] for _, r in results], float)
            slope = np.polyfit(ns, ys, 1)[0] * 0.1
            sens_rows.append([role, S.ROLES[role], key, n0, float(min(ys)), float(max(ys)),
                              float(max(ys) - min(ys)), float(slope)])
    S.fig_summary(summary_rows).savefig(out / "summary_metrics_vs_n.png", dpi=150, bbox_inches="tight")
    W.replace_sheet("sensitivity", ["role", "layer", "metric", "baseline_n", "min", "max", "range",
                                    "change_per_+0.1_n"], sens_rows)
    print("saved figures to", out)
    print("saved workbook", W.PATH)


def main(argv):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.serve:
        from . import webapps
        webapps.serve(args)
    elif args.tfb:
        import matplotlib
        matplotlib.use("Agg")
        from . import tfb_oxidation as T
        path = args.tfb_file or T.DATA
        records = T.run_all(path, progress=lambda i, n: print(f"  {i}/{n}") if i % 20 == 0 else None)
        print("saved to", T.save_outputs(records, T.load_nk(path)))
    else:
        import matplotlib
        matplotlib.use("Agg")
        batch(args)
