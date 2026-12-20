#!/usr/bin/env python3
"""Reproduce Figs. 7-11 of Neyts (1998).

Examples
    python main.py                          # all five figures
    python main.py --figures 9 11           # selected figures
    python main.py --n-minus 1.2+7j --n-e 2.0 --outdir output/my_run

The multilayer device mode has its own options: python main.py --mode device -h
"""
import argparse
import dataclasses
from pathlib import Path

import matplotlib

import config
from config import Params


def parse_layer(text):
    n, d = text.split(":")
    return complex(n), float(d)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["neyts", "device", "sensitivity", "trajectory"],
                    help="neyts: the paper's figures; device: multilayer efficiency; "
                         "sensitivity: angular emission vs. refractive indices, with web apps; "
                         "trajectory: index changes from a time series of patterns "
                         "(default: MODE in config.py)")
    ap.add_argument("--figures", type=int, nargs="+", default=[7, 8, 9, 10, 11],
                    choices=[7, 8, 9, 10, 11])
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--show", action="store_true", help="open plot windows")
    for f in dataclasses.fields(Params):
        flag = "--" + f.name.replace("_", "-")
        if f.name.startswith("layers"):
            ap.add_argument(flag, type=parse_layer, nargs="*", metavar="N:D")
        else:
            kind = str if f.name == "orientation" else f.type
            ap.add_argument(flag, type=kind, help=f"default: {f.default}")
    # "--m" abbreviated --min-position before --mode existed; keep that working
    ap.add_argument("--m", type=float, dest="min_position", default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    return ap.parse_args()


def selected_mode():
    """(mode, remaining arguments); each mode then has its own parser."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--mode", choices=["neyts", "device", "sensitivity", "trajectory"],
                    default=getattr(config, "MODE", "neyts"))
    known, rest = ap.parse_known_args()
    if known.mode not in ("neyts", "device", "sensitivity", "trajectory"):
        ap.error(f"MODE in config.py must be 'neyts', 'device', 'sensitivity' or 'trajectory', not {known.mode!r}")
    return known.mode, rest


def main():
    mode, rest = selected_mode()
    if mode == "device":
        from microcavity import device_cli
        return device_cli.main(rest)
    if mode == "sensitivity":
        from microcavity import sensitivity_cli
        return sensitivity_cli.main(rest)
    if mode == "trajectory":
        from microcavity import trajectory_cli
        return trajectory_cli.main(rest)
    args = parse_args()
    if args.mode not in (None, mode):
        raise SystemExit("error: write --mode out in full")
    overrides = {f.name: getattr(args, f.name) for f in dataclasses.fields(Params)
                 if getattr(args, f.name) is not None}
    p = Params(**overrides)
    if not args.show:
        matplotlib.use("Agg")
    from microcavity import plotting, quantities

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, number):
        path = out / f"fig{number}.png"
        fig.savefig(path, dpi=200)
        print("saved", path)

    maps = [n for n in args.figures if n != 11]
    if maps:
        data = quantities.contour_maps(p)
        for n in maps:
            save(plotting.make_contour(n, data), n)
    if 11 in args.figures:
        res = quantities.angular_pattern(p)
        save(plotting.angular_figure(res), 11)
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
