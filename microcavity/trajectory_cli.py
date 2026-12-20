"""Command line of option 4: `python main.py --mode trajectory`.

The record is a CSV file: the header holds `time` and the angles in degrees (0 included),
every row one time and the normalized intensities I(theta) / I(0).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import inversion as V, sensitivity as S

EXAMPLES = """examples:
  python main.py --mode trajectory --demo
  python main.py --mode trajectory record.csv --noise 0.005 --max-rate 0.001
  python main.py --mode trajectory record.csv --vary ETL:1.50:1.75 HTL:1.55:1.80 --only-falling HTL
"""


def build_parser():
    ap = argparse.ArgumentParser(prog="main.py --mode trajectory", epilog=EXAMPLES, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description="Refractive-index trajectories from a time series of "
                                             "angular patterns, selected by dynamic programming.")
    ap.add_argument("record", nargs="?", help="CSV file: time, then one column per angle")
    ap.add_argument("--demo", action="store_true", help="invert a synthetic record with a known answer")
    ap.add_argument("--stack", help="stack file (default: calibrated thesis Fig. 1.14 stack)")
    ap.add_argument("--vary", nargs="+", default=["ETL:1.50:1.75", "HTL:1.55:1.80"], metavar="ROLE:LOW:HIGH",
                    help="layers whose real index may change, with their range")
    ap.add_argument("--noise", type=float, default=0.005, help="standard deviation of I(theta)/I(0)")
    ap.add_argument("--max-rate", type=float, help="largest index change per unit of time")
    ap.add_argument("--only-rising", nargs="*", default=[], metavar="ROLE")
    ap.add_argument("--only-falling", nargs="*", default=[], metavar="ROLE")
    ap.add_argument("--start-tolerance", type=float, default=0.005,
                    help="how well the pristine indices of the stack file are known")
    ap.add_argument("--free-start", action="store_true", help="do not fix the first state")
    ap.add_argument("--step", type=float, default=0.005, help="spacing of the first index grid")
    ap.add_argument("--smoothing", type=float, help="weight of the smoothness term (default: from the noise)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--outdir", default="output/trajectory")
    return ap


def read_record(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    angles = np.array([float(a) for a in rows[0][1:]])
    values = np.array([[float(v) for v in r] for r in rows[1:]])
    return values[:, 0], angles, values[:, 1:]


def figure(r, truth=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(r.roles), figsize=(4.2 * len(r.roles), 3.2), squeeze=False, layout="constrained")
    for j, (ax, role) in enumerate(zip(axes[0], r.roles)):
        ax.fill_between(r.times, r.low[:, j], r.high[:, j], color=S.COLOURS[0], alpha=0.12, lw=0, label="allowed band")
        ax.plot(r.times, r.independent[:, j], "o", ms=3, color="#9c9c9c", label="independent fits")
        ax.plot(r.times, r.path[:, j], lw=2, color=S.COLOURS[0], label="selected trajectory")
        if truth is not None:
            ax.plot(r.times, truth[:, j], "--", lw=1.5, color="#191919", label="truth")
        S._style(ax)
        ax.set(xlabel="time", ylabel=f"refractive index, {role}")
    axes[0][0].legend(frameon=False, fontsize=8)
    return fig


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if bool(args.record) == args.demo:
        ap.error("give either a record file or --demo")
    axes = {}
    for text in args.vary:
        role, low, high = text.split(":")
        if role not in S.ROLES:
            ap.error(f"--vary: unknown layer {role!r}; choose from {', '.join(S.ROLES)}")
        axes[role] = (float(low), float(high))
    stack = S.load_baseline(args.stack)
    pristine = np.array([S.indices_of(stack)[role][0] for role in axes])
    if args.demo:
        times, angles = np.linspace(0, 1, 41), np.arange(0, 71, 5.0)
    else:
        times, angles, data = read_record(args.record)
    print(f"forward table: {9 ** len(axes)} engine runs ...")
    table = V.PatternTable.build(axes, angles, stack=stack, workers=args.workers)
    truth = None
    if args.demo:                                      # the first layer rises by 0.03, the others stay
        truth = pristine + np.outer(times, np.eye(len(axes))[0] * 0.03)
        clean, _ = table(truth)
        data = clean + args.noise * np.random.default_rng(0).standard_normal(clean.shape) * (angles > 0)
    direction = [(role in args.only_rising) - (role in args.only_falling) for role in axes]
    r = V.invert(times, data, table, args.noise, step=args.step, lam=args.smoothing,
                 start=None if args.free_start else (pristine, args.start_tolerance),
                 max_rate=None if args.max_rate is None else [args.max_rate] * len(axes),
                 direction=direction if any(direction) else None)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trajectory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time"] + [f"{role}_{what}" for what in ("trajectory", "low", "high", "independent") for role in axes]
                   + ["eta_out", "chi2", "chi2_min", "fit_ok"])
        for i, t in enumerate(times):
            w.writerow([t, *r.path[i].round(5), *r.low[i].round(5), *r.high[i].round(5), *r.independent[i].round(5),
                        round(r.eta_path[i], 5), round(r.chi2_path[i], 3), round(r.chi2_min[i], 3), bool(r.fit_ok[i])])
    fig = figure(r, truth)
    fig.savefig(out / "trajectory.png", dpi=200)
    for j, role in enumerate(axes):
        print(f"{role}: {r.path[0, j]:.4f} -> {r.path[-1, j]:.4f}  (allowed at the end: {r.low[-1, j]:.4f} to {r.high[-1, j]:.4f})")
    if not r.fit_ok.all():
        print(f"warning: {np.sum(~r.fit_ok)} of {len(times)} patterns are not described by any state; "
              "check the noise level and the fixed layers")
    print(f"written: {out / 'trajectory.csv'}, {out / 'trajectory.png'}")
