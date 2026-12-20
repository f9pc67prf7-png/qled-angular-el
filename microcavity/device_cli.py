"""Command line of `main.py --mode device`: tables, CSV files and figures."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

import config

from . import device as D
from . import sweeps
from .stackfile import Stack, StackError, load_spectrum, read_stack_file

LABELS = {"air": "air (eta_out)", "substrate": "substrate (glass)",
          "waveguide": "waveguide modes", "spp_abs": "SPP + absorption",
          "back": "back side", "absorption": "absorption (films)",
          "guided": "guided (n_g..n_e)", "evanescent": "evanescent (> n_e)"}
COLUMNS = {"spp_abs": "spp_and_absorption", "back": "back_side"}
EXAMPLES = """examples:
  python main.py --mode device --stack examples/qdled_conventional.yaml
  python main.py --mode device --stack my.yaml --emitter-average 10 --no-recycling
  python main.py --mode device --stack my.yaml --sweep-x ZnO:20:80:5 --sweep-y TFB:10:60:5
  python main.py --mode device --stack my.yaml --spectrum el.csv --no-thickness-sweep
  python main.py --mode device --stack my.yaml --convention kspace
"""


def parse_sweep(text):
    try:
        layer, low, high, step = text.rsplit(":", 3)
        return {"layer": layer, "min": float(low), "max": float(high), "step": float(step)}
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected NAME:MIN:MAX:STEP, got {text!r}") from None


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser():
    # no abbreviations: "--n-e" (a neyts option) must not mean --n-evanescent
    ap = argparse.ArgumentParser(
        prog="main.py --mode device", epilog=EXAMPLES, allow_abbrev=False,
        description="Out-coupling efficiency of a multilayer bottom-emitting device.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", help="YAML or JSON layer file (default: DEVICE in config.py)")
    ap.add_argument("--outdir", default="output/device")
    ap.add_argument("--no-recycling", action="store_true",
                    help="glass to air with T_ga only, no reflections back and forth")
    ap.add_argument("--emitter-average", type=positive_int, metavar="N",
                    help="average over N positions across the emitter layer "
                         "(replaces emitter_position)")
    ap.add_argument("--spectrum", metavar="CSV", help="EL spectrum: wavelength_nm,intensity")
    ap.add_argument("--spectrum-points", type=positive_int, default=21, metavar="N",
                    help="largest number of wavelengths computed (default 21)")
    ap.add_argument("--spp-boundary", type=float, metavar="N_EFF",
                    help="effective index separating TM waveguide modes (below) from "
                         "plasmons (above); default: found from the mode poles")
    ap.add_argument("--sweep-x", type=parse_sweep, metavar="NAME:MIN:MAX:STEP",
                    help="first axis of the thickness sweep (nm)")
    ap.add_argument("--sweep-y", type=parse_sweep, metavar="NAME:MIN:MAX:STEP",
                    help="second axis of the thickness sweep (nm)")
    ap.add_argument("--no-thickness-sweep", action="store_true")
    ap.add_argument("--convention", choices=list(D.CONVENTIONS), default="modes",
                    help="modes: waveguide vs. plasmon from the mode poles (default); "
                         "kspace: split by in-plane wavevector only, air = power into the "
                         "glass inside the escape cone (no glass-air interface)")
    numerics = D.Numerics()
    for name in ("n_ramp", "n_panel", "n_evanescent"):
        ap.add_argument("--" + name.replace("_", "-"), type=positive_int,
                        default=getattr(numerics, name), help="numerics (default %(default)s)")
    ap.add_argument("--show", action="store_true", help="open plot windows")
    return ap


def describe(stk):
    top = stk.data["outer_top"]
    if "d_nm" in top:
        parts = [f"{top['beyond']['name']}", f"{top['name']} {top['d_nm']:g}"]
    else:
        parts = [f"{top['name']} (semi-infinite)"]
    for layer in stk.layers:
        text = f"{layer['name']} {layer['d_nm']:g}"
        parts.append(f"[{text}]" if layer.get("emitter") else text)
    parts.append(f"{stk.data['substrate']['name']} (thick)")
    parts.append(stk.data["outer_bottom"]["name"])
    return " | ".join(parts) + "   (nm; [ ] = emitter)"


def breakdown_rows(results, f_h):
    return [("weighted", f_h, D.combine(results, f_h)),
            ("vertical", 0.0, D.combine(results, 0.0)),
            ("horizontal", 1.0, D.combine(results, 1.0))]


def print_table(rows, parts=D.PARTS):
    print(f"\n{'share of F (%)':24s}" + "".join(f"{name:>13s}" for name, _, _ in rows))
    for key in parts:
        print(f"{LABELS[key]:24s}" + "".join(f"{100 * r[key]:13.2f}" for _, _, r in rows))
    print(f"{'sum':24s}"
          + "".join(f"{100 * sum(r[k] for k in parts):13.2f}" for _, _, r in rows))
    for label, key in (("into glass, TE", "glass_TE"), ("into glass, TM", "glass_TM"),
                       ("into air, TE", "air_TE"), ("into air, TM", "air_TM")):
        print(f"{label:24s}" + "".join(f"{100 * r[key]:13.2f}" for _, _, r in rows))
    print(f"{'total power F':24s}" + "".join(f"{r['F']:13.4f}" for _, _, r in rows))


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    print("saved", path)


def run(args):
    source = read_stack_file(args.stack) if args.stack else config.DEVICE
    stk = Stack.from_mapping(source)
    defaults = stk.data.get("sweep") or {}
    if args.spp_boundary is not None and not args.spp_boundary >= 0:
        raise StackError("--spp-boundary must be >= 0")
    numerics = D.Numerics(args.n_ramp, args.n_panel, args.n_evanescent)
    positions = D.emitter_positions(stk, args.emitter_average)
    spectrum = (load_spectrum(args.spectrum, args.spectrum_points) if args.spectrum
                else [(stk.data["wavelength_nm"], 1.0)])
    recycling = not args.no_recycling
    parts = D.CONVENTIONS[args.convention]
    kspace = args.convention == "kspace"
    options = dict(positions=positions, spectrum=spectrum, numerics=numerics,
                   recycling=recycling, convention=args.convention)

    # sweep axes are checked before any work is done
    axes = None
    if not args.no_thickness_sweep:
        # command line, then the stack file, then SWEEP in config.py
        x_spec = args.sweep_x or defaults.get("x") or config.SWEEP["x"]
        y_spec = args.sweep_y or defaults.get("y") or config.SWEEP["y"]
        explicit = args.sweep_x or args.sweep_y or defaults
        try:
            sweeps.axis_values(x_spec, stk), sweeps.axis_values(y_spec, stk)
            if x_spec["layer"] == y_spec["layer"]:
                raise StackError("the two sweep axes must be different layers")
            axes = x_spec, y_spec
        except StackError as err:
            if explicit:
                raise
            print(f"thickness sweep skipped: {err}")

    theta_deg = np.linspace(0, 90, 181)
    results = D.evaluate(stk, spp_index=args.spp_boundary, theta=np.radians(theta_deg),
                         **options)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    f_h = stk.data["f_h"]
    print(describe(stk))
    wl_text = (f"{spectrum[0][0]:g} nm" if len(spectrum) == 1 else
               f"spectrum {args.spectrum}: {len(spectrum)} wavelengths "
               f"{spectrum[0][0]:.1f}-{spectrum[-1][0]:.1f} nm")
    where = (f"average of {len(positions)} emitter positions" if args.emitter_average
             else f"emitter position {positions[0]:g}")
    glass_air = ("ignored (k-space convention)" if kspace else
                 f"substrate recycling {'on' if recycling else 'OFF'}")
    print(f"{wl_text}; {where}; f_h = {f_h:g}; glass-air interface: {glass_air}")
    if args.spectrum and not stk.has_dispersion:
        print("note: n and k are constant over the spectrum")
    rows = breakdown_rows(results, f_h)
    print_table(rows, parts)

    main = max(results, key=lambda r: r["weight"])
    if kspace:
        print(f"\nk-space convention: guided for n_eff up to {main['n_eff_te_end']:.3f} "
              "(emitter index), evanescent above; no modes are located")
    else:
        modes = ", ".join(f"{m.pol} {m.n_eff.real:.3f}+{abs(m.n_eff.imag):.3f}i"
                          for m in main["modes"]) or "none found"
        print(f"\nmode effective indices at {main['wavelength']:.1f} nm: {modes}")
        print(f"waveguide window: n_eff up to {main['n_eff_te_end']:.3f} (TE), "
              f"{main['n_eff_tm_end']:.3f} (TM); it starts at the escape light line")
    closure = max(r["closure"] for r in results)
    verdict = "ok" if closure <= D.CLOSURE_TOLERANCE else "NOT within tolerance"
    print(f"closure |sum of parts / F - 1| = {closure:.1e} "
          f"(tolerance {D.CLOSURE_TOLERANCE:.0e}: {verdict})")

    header = (["orientation", "f_h", "eta_out"] + [COLUMNS.get(k, k) for k in parts]
              + ["sum", "F", "glass_TE", "glass_TM", "air_TE", "air_TM"])
    table = [[name, value, r["eta_out"], *(r[k] for k in parts),
              sum(r[k] for k in parts), r["F"],
              r["glass_TE"], r["glass_TM"], r["air_TE"], r["air_TM"]]
             for name, value, r in rows]
    print()
    write_csv(out / "results.csv", header, table)

    from . import device_plots

    figures = {}
    weighted = rows[0][2]
    eta = weighted["eta_out"]
    total, te, tm = weighted["angular"], weighted["angular_TE"], weighted["angular_TM"]
    cos = np.cos(np.radians(theta_deg))
    cos[-1] = 0.0
    if kspace:      # the pattern is always the real one in air, with the glass-air interface
        sin = np.sin(np.radians(theta_deg))
        eta = float(np.trapezoid(2 * np.pi * sin * total, np.radians(theta_deg)))
        print(f"angular pattern: physical air side (power in air {100 * eta:.2f} %, "
              "with the glass-air interface)")
    write_csv(out / "angular_air.csv",
              ["theta_deg", "TE_per_sr", "TM_per_sr", "total_per_sr",
               "lambertian_same_power", "lambertian_same_normal"],
              zip(theta_deg, te, tm, total, eta * cos / np.pi, total[0] * cos))
    figures["angular_air"] = device_plots.angular_figure(theta_deg, te, tm, total, eta)
    if total[0] > 0:
        print(f"eta_out / (pi * intensity at 0 deg) = {eta / (np.pi * total[0]):.3f} "
              "(1 for a Lambertian emitter)")

    fh = sweeps.fh_sweep(results, parts=parts)
    write_csv(out / "sweep_fh.csv",
              ["f_h", "eta_out"] + [COLUMNS.get(k, k) for k in parts if k != "air"] + ["F"],
              zip(fh["f_h"], fh["eta_out"],
                  *(fh[k] for k in parts if k != "air"), fh["F"]))
    reference = stk.data.get("reference")
    figures["sweep_fh"] = device_plots.fh_figure(fh, reference)
    for point in reference or []:
        here = D.combine(results, point["f_h"])["eta_out"]
        print(f"f_h = {point['f_h']:g}: this run {100 * here:.1f} %, "
              f"{point.get('label', 'reference')} {100 * point['eta_out']:.1f} %")

    if axes:
        sweep = sweeps.thickness_sweep(stk, *axes, progress=True, **options)
        write_csv(out / "sweep_thickness.csv",
                  [f"{sweep['x_layer']}_nm", f"{sweep['y_layer']}_nm", "eta_out", "F"],
                  ([x, y, sweep["eta_out"][j, i], sweep["F"][j, i]]
                   for j, y in enumerate(sweep["y"]) for i, x in enumerate(sweep["x"])))
        nominal = tuple(stk.layers[stk.layer_index(a["layer"])]["d_nm"] for a in axes)
        figures["sweep_thickness"] = device_plots.thickness_figure(sweep, nominal)
        j, i = np.unravel_index(np.argmax(sweep["eta_out"]), sweep["eta_out"].shape)
        print(f"thickness sweep: eta_out {100 * sweep['eta_out'].min():.1f} - "
              f"{100 * sweep['eta_out'].max():.1f} %, maximum at "
              f"{sweep['x_layer']} = {sweep['x'][i]:g} nm, "
              f"{sweep['y_layer']} = {sweep['y'][j]:g} nm")
        on_edge = [name for name, index, size in (
            (sweep["x_layer"], i, len(sweep["x"])), (sweep["y_layer"], j, len(sweep["y"])))
            if size > 1 and index in (0, size - 1)]
        if on_edge:
            print(f"  note: the maximum lies on the edge of the range for {', '.join(on_edge)}")

    for name, fig in figures.items():
        path = out / f"{name}.png"
        fig.savefig(path, dpi=200)
        print("saved", path)

    info = {"stack": stk.data, "positions": list(map(float, positions)),
            "spectrum": spectrum, "recycling": recycling, "convention": args.convention,
            "numerics": vars(numerics), "spp_boundary_override": args.spp_boundary,
            "modes": [{"pol": m.pol, "n_eff": [m.n_eff.real, m.n_eff.imag]}
                      for m in main["modes"]],
            "waveguide_window_end_n_eff": {"TE": main["n_eff_te_end"],
                                           "TM": main["n_eff_tm_end"]},
            "closure": closure, "numpy": np.__version__}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print("saved", out / "run_info.json")


def main(argv):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")
    try:
        run(args)
    except StackError as err:
        ap.error(str(err))
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
