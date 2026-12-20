"""Checks of the device mode, and that the neyts mode is unchanged.

Run by validate.py; the stacks used here are defined in this file, so editing
config.py or the example file does not change what is tested.
"""
import json
import subprocess
import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
import make_reference                                              # noqa: E402

from config import Params                                          # noqa: E402
from microcavity import device as D, modes, quantities, sweeps     # noqa: E402
from microcavity.dipole import CHANNELS, Cavity                    # noqa: E402
from microcavity.optics import stack                               # noqa: E402
from microcavity.stackfile import (Stack, StackError, build_params,  # noqa: E402
                                   load_spectrum, read_stack_file)

FAILED = []


def check(name, error, tol):
    ok = bool(np.isfinite(error) and error <= tol)
    print(f"  {name:60s} {error:8.1e}  (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")
    if not ok:
        FAILED.append((name, float(error)))


def expect(name, ok):
    print(f"  {name:60s} {'ok' if ok else 'FAIL'}")
    if not ok:
        FAILED.append((name, "failed"))


# --- test stacks -------------------------------------------------------------
def L(name, d, n, k=0.0, **extra):
    return {"name": name, "d_nm": d, "n": n, "k": k, **extra}


def M(name, n, k=0.0, **extra):
    return {"name": name, "n": n, "k": k, **extra}


def base(**changes):
    data = {"wavelength_nm": 630, "outer_top": M("Al", 1.37, 7.62),
            "layers": [L("ZnO", 40, 1.9), L("QD", 20, 1.9, emitter=True),
                       L("TFB", 30, 1.7), L("PEDOT", 40, 1.5, 0.02),
                       L("ITO", 100, 1.85, 0.01)],
            "substrate": M("glass", 1.52), "outer_bottom": M("air", 1.0),
            "emitter_position": 0.5, "f_h": 2 / 3}
    data.update(changes)
    return data


def edited(**by_name):
    """base() with {layer: {key: value}} changes."""
    data = base()
    for layer in data["layers"]:
        layer.update(by_name.get(layer["name"], {}))
    return data


def lossless(ito=400, top=M("air", 1.0)):
    return base(outer_top=top,
                layers=[L("ZnO", 40, 1.85), L("QD", 20, 2.0, emitter=True),
                        L("TFB", 30, 1.7), L("PEDOT", 40, 1.5), L("ITO", ito, 1.95)])


FINITE_AL = M("Al", 1.37, 7.62, d_nm=25, beyond=M("air", 1.0))

THETA = np.radians([0.0, 30.0, 60.0, 85.0])


def outputs(data, simplify=True, positions=None, numerics=None):
    """Every reported number of a stack, as one vector; plus the raw result."""
    res = D.evaluate(Stack.from_mapping(data), positions=positions, numerics=numerics,
                     simplify=simplify, theta=THETA)
    vector = []
    for f_h in (2 / 3, 0.0, 1.0):
        c = D.combine(res, f_h)
        vector += [c["eta_out"], c["F"], *(c[k] for k in D.PARTS),
                   *c["angular_TE"], *c["angular_TM"]]
    return np.array(vector, float), res[0]


def fractions(data, **kw):
    res = D.evaluate(Stack.from_mapping(data), **kw)
    rows = [D.combine(res, f_h) for f_h in (2 / 3, 0.0, 1.0)]
    return (np.array([[r[k] for k in D.PARTS] for r in rows]),
            np.array([r["F"] for r in rows]), res[0])


# --- 1. Option 1 -------------------------------------------------------------
def neyts_unchanged():
    print("\n1. neyts mode is identical to the code before the device mode")
    stored = json.loads(make_reference.META.read_text())
    here = make_reference.environment()
    same_libraries = here == stored["environment"]
    old, new = np.load(make_reference.NPZ), make_reference.compute_arrays()
    expect(f"{len(old.files)} arrays: same names and shapes", set(old.files) == set(new)
           and all(old[k].shape == new[k].shape for k in old.files))
    if same_libraries:
        expect("arrays equal bit for bit", all(np.array_equal(old[k], new[k], equal_nan=True) for k in old.files))
    else:                                              # other versions round the last digit differently
        print(f"  note: reference made with {stored['environment']}, running {here}:"
              " arrays are compared with a tolerance, PNG files are not compared")
        error = 0.0
        for k in old.files:
            a, b = np.asarray(old[k]), np.asarray(new[k])
            if not np.array_equal(a, b, equal_nan=True):
                finite = np.isfinite(a)
                error = max(error, np.inf if not np.array_equal(finite, np.isfinite(b))
                            else np.max(np.abs(a - b)[finite]) / np.max(np.abs(a[finite])))
        check("arrays equal within rounding (relative difference)", error, 1e-12)
    cli = make_reference.run_cli()
    for case, result in stored["cli"].items():
        expect(f"{case}: console output identical", cli[case]["stdout"] == result["stdout"])
        if same_libraries:
            expect(f"{case}: {len(result['png'])} PNG file(s) identical", cli[case]["png"] == result["png"])
        else:
            expect(f"{case}: {len(result['png'])} PNG file(s) written", set(cli[case]["png"]) == set(result["png"]))


# --- 2. reduction ------------------------------------------------------------
def neyts_stack(p, scaled, position):
    """The neyts structure as a device stack with an index-matched 'substrate'."""
    film = lambda i, n, d: L(f"layer{i}", d, complex(n).real, complex(n).imag)
    minus = [film(i, n, d) for i, (n, d) in enumerate(p.layers_minus)][::-1]
    plus = [film(i + 10, n, d) for i, (n, d) in enumerate(p.layers_plus)]
    emitter = L("ZnS", scaled * p.wavelength / p.n_e, p.n_e, emitter=True)
    outer = M("air", complex(p.n_plus).real)
    return Stack.from_mapping(base(
        wavelength_nm=p.wavelength, layers=minus + [emitter] + plus,
        outer_top=M("Al", complex(p.n_minus).real, complex(p.n_minus).imag),
        substrate=outer, outer_bottom=outer, emitter_position=position))


def reduction():
    print("\n2. device mode reproduces the neyts mode (Figs. 7-11)")
    w = D.channel_weights(2 / 3)
    paper = lambda **kw: Params(**{**make_reference.PINNED, **kw})
    for label, p in (("paper structure", paper(n_thickness=9, n_position=9,
                                               thickness_min=0.1)),
                     ("with extra layer", paper(n_minus=1.2 + 7j,
                                                layers_plus=[(1.5, 100.0)],
                                                n_thickness=5, n_position=5,
                                                thickness_min=0.2))):
        old = quantities.contour_maps(p, progress=False)
        y = old["y"][1:]                   # y = 0 touches the metal: F diverges
        new = {k: np.empty((len(y), len(old["x"]))) for k in ("P0", "E", "F", "E_rad")}
        for i, scaled in enumerate(old["x"]):
            res = D.evaluate(neyts_stack(p, scaled, 0.5), positions=y, detail=False,
                             theta=np.array([0.0]))[0]
            new["F"][:, i], new["E"][:, i] = w @ res["F"], w @ res["air"]
            new["P0"][:, i] = (np.tensordot(w, res["angular"], 1))[:, 0]
            new["E_rad"][:, i] = new["E"][:, i] / new["F"][:, i]
        for key, figure in (("P0", 7), ("E", 8), ("F", 9), ("E_rad", 10)):
            reference = old[key][1:]
            error = np.max(np.abs(new[key] - reference)) / np.max(np.abs(reference))
            check(f"{label}: Fig. {figure} ({reference.size} points)", error, 1e-5)
    p = paper()
    reference = quantities.angular_pattern(p)
    res = D.evaluate(neyts_stack(p, p.fig11_thickness, p.fig11_position), detail=False)[0]
    check("Fig. 11: total power F", abs(float(w @ res["F"][:, 0]) / reference["F"] - 1), 1e-5)
    full = D.evaluate(neyts_stack(p, 0.73, 1.0))[0]
    found = {(m.pol, round(float(m.n_eff.real), 2)) for m in full["modes"]}
    expect("Fig. 11: mode search finds the trapped modes near 121 and 147 deg",
           {("TE", round(2.3 * np.sin(np.radians(121)), 2))} <= found
           and any(pol == "TM" and abs(n - 2.3 * np.sin(np.radians(147))) < 0.02
                   for pol, n in found))


# --- 3. invariance -----------------------------------------------------------
def with_layers(data, layers, **changes):
    return {**data, "layers": layers, **changes}


def invariance():
    print("\n3. changes that must not change any result (largest absolute change)")
    data = base()
    zno, qd, tfb, pedot, ito = data["layers"]
    ghost = L("ghost", 0, 2.7, 1.0)
    split = lambda l, a: [dict(l, name=l["name"] + "_a", d_nm=a),
                          dict(l, name=l["name"] + "_b", d_nm=l["d_nm"] - a)]
    variants = {
        "0 nm layers everywhere": with_layers(
            data, [ghost, zno, ghost, qd, ghost, tfb, pedot, ito, ghost]),
        "Al-index layer on semi-infinite Al": with_layers(
            data, [L("Al2", 30, 1.37, 7.62), zno, qd, tfb, pedot, ito]),
        "glass-index layer next to the glass": with_layers(
            data, [zno, qd, tfb, pedot, ito, L("glass2", 50, 1.52)]),
        "same index as neighbour (ZnO 25 + 15, TFB 8 + 22)": with_layers(
            data, [*split(zno, 25), qd, *split(tfb, 8), pedot, ito]),
        "every other layer split into halves": with_layers(
            data, [*split(zno, 20), qd, *split(tfb, 15), *split(pedot, 20),
                   *split(ito, 50)]),
        "emitter-index spacer split off the emitter": with_layers(
            data, [zno, L("spacer", 6, 1.9), dict(qd, d_nm=14), tfb, pedot, ito],
            emitter_position=(10 - 6) / 14),
    }
    reference, _ = outputs(data)
    for name, variant in variants.items():
        for simplify in (True, False):
            value, _ = outputs(variant, simplify)
            check(f"{name}{'' if simplify else ' [no merging]'}",
                  np.max(np.abs(value - reference)), 1e-6)
    finite = base(outer_top=FINITE_AL)
    halves = with_layers(finite, [L("AlHalf", 12.5, 1.37, 7.62), *finite["layers"]],
                         outer_top=dict(FINITE_AL, d_nm=12.5))
    reference, _ = outputs(finite)
    for simplify in (True, False):
        value, _ = outputs(halves, simplify)
        check(f"finite Al split into halves{'' if simplify else ' [no merging]'}",
              np.max(np.abs(value - reference)), 1e-6)


# --- 4. uniform medium -------------------------------------------------------
def uniform_medium():
    print("\n4. dipole in an infinite uniform medium")
    medium = M("m", 1.8)
    data = base(outer_top=medium, substrate=medium, outer_bottom=medium,
                layers=[L("a", 40, 1.8), L("e", 20, 1.8, emitter=True), L("b", 100, 1.8)])
    for simplify in (True, False):
        res = D.evaluate(Stack.from_mapping(data), simplify=simplify,
                         positions=np.array([0.1, 0.5]))[0]
        tag = "" if simplify else " [no merging]"
        for name, f_h, F in (("vertical", 0.0, res["F"][0]),
                             ("horizontal", 1.0, res["F"][1] + res["F"][2])):
            check(f"F = 1, {name}{tag}", np.max(np.abs(F - 1)), 1e-6)
            c = D.combine([res], f_h)
            check(f"half to each side, {name}{tag}",
                  max(abs(c["air"] - 0.5), abs(c["back"] - 0.5)), 1e-6)


# --- 5. energy conservation --------------------------------------------------
def energy_conservation():
    print("\n5. loss-free: F = escape through both outer media + guided modes (modes.py)")
    for ito, position in ((100, 0.5), (400, 0.3), (900, 0.7), (2000, 0.2)):
        stk = Stack.from_mapping({**lossless(ito), "emitter_position": position})
        p, d_e, n_air = build_params(stk, 630, D.Numerics())
        dev = D.Device(p, d_e, [position], n_air)
        res = dev.breakdown()
        _, glass, back, _ = dev.radiative()
        cav = Cavity(p)
        for name, channels, weights in (
                ("vertical", [0], {"perp": 1.0, "par": 0.0}),
                ("horizontal", [1, 2], {"perp": 0.0, "par": 1.0})):
            cav.weights = weights
            guided = modes.guided_power(cav, d_e, position * d_e)[0]
            F = res["F"][channels, 0].sum()
            escaped = (glass + back)[channels, 0].sum()
            check(f"ITO {ito} nm, {name}: F = {F:.4f}, guided {guided:.4f}",
                  abs(escaped + guided - F) / F, 1e-4)
            check(f"ITO {ito} nm, {name}: 'waveguide' = guided modes",
                  abs(res["waveguide"][channels, 0].sum() - guided) / F, 1e-4)
            check(f"ITO {ito} nm, {name}: no SPP or absorption",
                  abs(res["spp_abs"][channels, 0].sum()) / F, 1e-5)
        for pol in ("TE", "TM"):
            reference = np.sort(modes.find_modes(cav, pol, d_e)) / cav.k0
            found = np.sort([m.n_eff.real for m in res["modes"] if m.pol == pol])
            same = len(found) == len(reference)
            check(f"ITO {ito} nm: {len(reference)} {pol} mode(s), search vs modes.py",
                  np.max(np.abs(found - reference), initial=0) if same else np.inf, 1e-6)
    for data, expected in ((base(), [("TE", 1.573), ("TM", 1.811)]),):
        res = D.evaluate(Stack.from_mapping(data))[0]
        found = [(m.pol, round(float(m.n_eff.real), 3)) for m in res["modes"]]
        expect(f"lossy metal stack: modes {found}", found == expected)
    mirror = lambda n: base(outer_top=M("mirror", n, 7.62),
                            layers=lossless(100)["layers"])
    a, b = fractions(mirror(0.0))[0], fractions(mirror(1e-5))[0]
    check("loss-free metal (plasmon) vs. loss 1e-5: breakdown", np.max(np.abs(a - b)), 1e-4)


# --- 6. convergence ----------------------------------------------------------
def convergence_cases():
    return {
        "example-like stack": (base(), None),
        "emitter 8 nm from Al": ({**edited(ZnO={"d_nm": 8}), "emitter_position": 0.1}, None),
        "ITO 600 nm (several TM modes)": (edited(ITO={"d_nm": 600}), None),
        "finite Al 25 nm, air behind": (base(outer_top=FINITE_AL), None),
        "emitter index below glass": (edited(QD={"n": 1.45}), None),
        "emitter directly on Al": (edited(ZnO={"d_nm": 0}), None),
        "loss-free metal": (base(outer_top=M("mirror", 0.0, 7.62),
                                 layers=lossless(100)["layers"]), None),
        "average of 5 positions": (base(), (np.arange(5) + 0.5) / 5),
    }


def convergence():
    print("\n6. convergence: largest absolute change of any fraction of F")
    variants = {"grid x2, atol/100": D.Numerics(120, 48, 800, atol=1e-9),
                "path end x2": D.Numerics(reach=2.0),
                "path end x1.4": D.Numerics(reach=1.4),
                "path depth 0.02": D.Numerics(depth=0.02),
                "path depth 0.10": D.Numerics(depth=0.10)}
    closures, passive = [], []
    for case, (data, positions) in convergence_cases().items():
        parts, F, res = fractions(data, positions=positions)
        closures.append(res["closure"])
        passive.append(-min(res["absorbed_radiative"].min(), 0.0))
        worst, worst_name = 0.0, ""
        for name, numerics in variants.items():
            other, F2, _ = fractions(data, positions=positions, numerics=numerics)
            change = max(np.max(np.abs(other - parts)), np.max(np.abs(F2 / F - 1)))
            if change >= worst:
                worst, worst_name = change, name
        check(f"{case} (worst: {worst_name})", worst, 1e-3)
    check("closure |sum of parts / F - 1|, all cases above", max(closures),
          D.CLOSURE_TOLERANCE)
    check("no negative absorption (sign convention of k)", max(passive), 1e-9)


# --- 7. independent plane-wave calculation -----------------------------------
def plane_wave(ns, ds, k0, kappa, pol, probe, depth):
    """Characteristic matrices; shares no code with microcavity.optics.

    A plane wave of unit amplitude is incident from ns[0] on films ds (ns[1:-1]).
    Returns tangential E and H, relative to their incident values, at `depth`
    into film `probe`, and the amplitude reflection coefficient. E is E_x (TM) or
    E_y (TE); H is Z0 times the other tangential component.
    """
    q = [np.sqrt(complex((n * k0) ** 2 - kappa ** 2)) for n in ns]
    q = [v if v.imag >= 0 else -v for v in q]
    eta = [v / k0 if pol == "TE" else complex(n) ** 2 * k0 / v for v, n in zip(q, ns)]

    def back(E, H, i, s):          # fields a distance s nearer the incidence side
        c, sn = np.cos(q[i] * s), np.sin(q[i] * s)
        return c * E - 1j * sn / eta[i] * H, -1j * eta[i] * sn * E + c * H

    E, H = 1.0 + 0j, eta[-1]
    for film in range(len(ds) - 1, -1, -1):
        if film == probe:
            E_probe, H_probe = back(E, H, film + 1, ds[film] - depth)
        E, H = back(E, H, film + 1, ds[film])
    incident = (E + H / eta[0]) / 2
    return (E_probe / incident, H_probe / (eta[0] * incident),
            (E - H / eta[0]) / 2 / incident)


def reciprocity_density(p, d_e, z, side, kappa):
    """K_side,T per channel from the field at the dipole (reciprocity)."""
    near, far = (p.layers_plus, p.layers_minus) if side == "+" else (p.layers_minus,
                                                                     p.layers_plus)
    n_in, n_out = (p.n_plus, p.n_minus) if side == "+" else (p.n_minus, p.n_plus)
    films = list(near)[::-1] + [(p.n_e, d_e)] + list(far)
    ns = [n_in] + [n for n, _ in films] + [n_out]
    ds = [d for _, d in films]
    depth = d_e - z if side == "+" else z
    k0, n_in = 2 * np.pi / p.wavelength, complex(n_in).real
    cos = np.sqrt(1 - (kappa / (n_in * k0)) ** 2)
    out = []
    for pol, orientation in (("TM", "perp"), ("TM", "par"), ("TE", "par")):
        E, H, _ = plane_wave(ns, ds, k0, kappa, pol, len(near), depth)
        if orientation == "perp":            # E_z = -kappa H / (k0 eps)
            field = (kappa * n_in * abs(H) / (k0 * p.n_e ** 2)) ** 2
        else:                                # azimuthal average gives 1/2
            field = 0.5 * abs(E) ** 2 * (cos ** 2 if pol == "TM" else 1.0)
        per_sr = 3 / (8 * np.pi) * n_in / p.n_e * field
        out.append(np.pi * per_sr / ((n_in * k0) ** 2 * cos))
    return np.array(out)


def plane_wave_checks():
    print("\n7. transmitted power vs. plane waves incident from outside")
    cases = (("example-like", base(), ("+",)),
             ("finite Al, both sides", base(outer_top=FINITE_AL), ("+", "-")),
             ("emitter index below glass", edited(QD={"n": 1.45}), ("+",)),
             ("loss-free, both sides", lossless(400), ("+", "-")))
    for name, data, sides in cases:
        stk = Stack.from_mapping({**data, "emitter_position": 0.3})
        p, d_e, n_air = build_params(stk, 630, D.Numerics())
        dev = D.Device(p, d_e, [0.3], n_air)
        for side in sides:
            n_in = complex(p.n_plus if side == "+" else p.n_minus).real
            k_in = n_in * dev.cav.k0
            kappa = k_in * np.array([0.01, 0.3, 0.6, 0.9, 0.955, 0.97, 0.999])
            ours = dev.transmitted(kappa, dev.cav.coefficients(kappa), side)[:, 0, :]
            other = np.array([reciprocity_density(p, d_e, 0.3 * d_e, side, k)
                              for k in kappa]).T
            check(f"{name}, side {side}: density per channel",
                  np.max(np.abs(ours - other)) / np.max(other), 1e-9)
            # integrated over the outer hemisphere, split at the other light lines
            lines = [dev.cav.ke, np.real(p.n_plus) * dev.cav.k0]
            if np.imag(p.n_minus) == 0:
                lines.append(np.real(p.n_minus) * dev.cav.k0)
            edges = sorted({0.0, np.pi / 2,
                            *(np.arcsin(v / k_in) for v in lines if v < k_in)})
            x, w = np.polynomial.legendre.leggauss(300)
            total = 0
            for a, b in zip(edges[:-1], edges[1:]):
                theta = a + (x + 1) * (b - a) / 2
                k = k_in * np.sin(theta)
                values = np.array([reciprocity_density(p, d_e, 0.3 * d_e, side, v)
                                   for v in k]).T
                total = total + values @ (w * (b - a) / 2 * 2 * k_in ** 2
                                          * np.sin(theta) * np.cos(theta))
            integrated = dev.radiative()[1 if side == "+" else 2][:, 0]
            check(f"{name}, side {side}: integrated power",
                  np.max(np.abs(integrated - total)) / np.max(total), 1e-5)
        # reflectance of the device seen from the glass
        k0 = dev.cav.k0
        films = list(p.layers_plus)[::-1] + [(p.n_e, d_e)] + list(p.layers_minus)
        error = 0.0
        for pol in ("TE", "TM"):
            for kappa in (0.2 * k0, 0.9 * k0):
                ns = [p.n_plus] + [n for n, _ in films] + [p.n_minus]
                r = plane_wave(ns, [d for _, d in films], k0, kappa, pol, 0, 0.0)[2]
                ours = stack(p.n_plus, films, p.n_minus, k0, np.array([kappa]), pol)[0][0]
                error = max(error, abs(abs(r) ** 2 - abs(ours) ** 2))
        check(f"{name}: R_sg seen from the glass", error, 1e-9)


def incoherent_substrate():
    print("\n   incoherent glass: formula vs. coherent films averaged over glass thickness")
    for name, data in (("example-like", base()), ("finite Al", base(outer_top=FINITE_AL))):
        p, d_e, n_air = build_params(Stack.from_mapping(data), 630, D.Numerics())
        dev = D.Device(p, d_e, [0.5], n_air)
        error = scale = 0.0
        for fraction in (0.05, 0.4, 0.7, 0.9):
            kappa = np.array([fraction * dev.k_air])
            formula = dev.air_density(kappa, dev.cav.coefficients(kappa))[:, 0, 0]
            period = np.pi / np.sqrt((complex(p.n_plus).real * dev.cav.k0) ** 2
                                     - kappa[0] ** 2)
            total = np.zeros(3)
            samples = 512
            for j in range(samples):
                thick = replace(p, n_plus=complex(n_air), layers_plus=list(p.layers_plus)
                                + [(p.n_plus, 5000 + j * period / samples)])
                cav = Cavity(thick)
                cav.weights = {"perp": 1.0, "par": 1.0}
                coef = cav.coefficients(kappa)
                total += [cav.directed_density(kappa, coef, d_e, 0.5 * d_e,
                                               channels=(ch,))[ch[0]][0, 0]
                          for ch in CHANNELS]
            error = max(error, np.max(np.abs(total / samples - formula)))
            scale = max(scale, np.max(formula))
        check(f"{name}: T_ga / (1 - R_ga R_sg)", error / scale, 1e-9)


# --- further checks ----------------------------------------------------------
def consistency():
    print("\n   further consistency checks")
    stk = Stack.from_mapping(base())
    x, w = np.polynomial.legendre.leggauss(200)
    theta = (x + 1) * np.pi / 4
    c = D.combine(D.evaluate(stk, theta=theta, detail=False), 2 / 3)
    integral = np.sum(w * np.pi / 4 * 2 * np.pi * np.sin(theta) * c["angular"])
    check("angular pattern in air integrates to eta_out", abs(integral - c["eta_out"]), 1e-6)
    check("TE + TM = total", np.max(np.abs(c["angular_TE"] + c["angular_TM"] - c["angular"])),
          1e-12)

    reference, _ = outputs(base())
    value, _ = outputs(base(), positions=D.emitter_positions(stk, 1))
    check("--emitter-average 1 = emitter_position 0.5", np.max(np.abs(value - reference)),
          1e-12)

    on = D.combine(D.evaluate(stk, detail=False), 2 / 3)["eta_out"]
    off = D.combine(D.evaluate(stk, detail=False, recycling=False), 2 / 3)["eta_out"]
    expect(f"recycling raises eta_out ({100 * off:.2f} % -> {100 * on:.2f} %)", off < on)

    axis = lambda name, v: {"layer": name, "min": v, "max": v, "step": 1}
    point = sweeps.thickness_sweep(stk, axis("ZnO", 40), axis("TFB", 30))["eta_out"][0, 0]
    check("thickness sweep at the given thicknesses = main result", abs(point - on), 1e-9)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "one.csv"
        path.write_text("wavelength_nm,intensity\n630,5\n")
        one = D.combine(D.evaluate(stk, spectrum=load_spectrum(path), detail=False), 2 / 3)
        check("one-line spectrum at 630 nm = no spectrum", abs(one["eta_out"] - on), 1e-12)
        wl = np.linspace(570, 690, 301)
        path.write_text("".join(f"{a},{np.exp(-0.5 * ((a - 630) / 15) ** 2)}\n" for a in wl))
        listed = base(wavelengths_nm=[500, 700],
                      substrate=M("glass", [1.52, 1.52], [0, 0]))
        coarse, fine, flat = (
            D.combine(D.evaluate(Stack.from_mapping(data), detail=False,
                                 spectrum=load_spectrum(path, n)), 2 / 3)["eta_out"]
            for data, n in ((base(), 21), (base(), 81), (listed, 21)))
        check("spectrum: 21 vs. 81 wavelengths", abs(coarse - fine), 1e-4)
        check("constant n, k given as per-wavelength lists", abs(coarse - flat), 1e-12)


def input_errors():
    print("\n   input handling")
    layers = base()["layers"]
    swap = lambda i, **kw: [dict(l, **kw) if j == i else l for j, l in enumerate(layers)]
    bad = {
        "two emitters": base(layers=swap(0, emitter=True)),
        "no emitter": base(layers=swap(1, emitter=False)),
        "emitter with k > 0": base(layers=swap(1, k=0.1)),
        "negative k": base(layers=swap(0, k=-0.1)),
        "unfilled placeholder '<n>'": base(layers=swap(0, n="<n>")),
        "absorbing substrate": base(substrate=M("glass", 1.5, 0.1)),
        "misspelled key": base(layers=swap(0, d=3)),
        "finite Al without 'beyond'": base(outer_top=M("Al", 1.37, 7.62, d_nm=30)),
        "dipole on the metal face": {**edited(ZnO={"d_nm": 0}), "emitter_position": 0.0},
    }
    for name, data in bad.items():
        try:
            D.evaluate(Stack.from_mapping(data), detail=False)
            expect(f"rejected: {name}", False)
        except StackError:
            expect(f"rejected: {name}", True)
    example = Stack.from_mapping(read_stack_file(ROOT / "examples" / "qdled_conventional.yaml"))
    expect("example stack file loads and has one emitter", example.emitter["name"] == "QD")
    with tempfile.TemporaryDirectory() as tmp:
        as_json = Path(tmp) / "stack.json"
        as_json.write_text(json.dumps(base()))
        run = subprocess.run(
            [sys.executable, str(ROOT / "main.py"), "--mode", "device", "--stack",
             str(as_json), "--sweep-x", "ZnO:30:50:10", "--sweep-y", "TFB:20:40:10",
             "--outdir", tmp], cwd=ROOT, capture_output=True, text=True)
        names = {f.name for f in Path(tmp).iterdir()}
        cli = lambda *args: subprocess.run([sys.executable, str(ROOT / "main.py"), *args],
                                           cwd=ROOT, capture_output=True, text=True)
        for label, args in (("device option in neyts mode", ("--mode", "neyts", "--stack", "x")),
                            ("neyts option in device mode", ("--mode", "device", "--n-e", "2")),
                            ("abbreviated --mode", ("--mod", "device")),
                            ("missing stack file", ("--mode", "device", "--stack", "no.yaml"))):
            result = cli(*args)
            expect(f"command line rejects: {label}",
                   result.returncode != 0 and "Traceback" not in result.stderr)
        probe = ("import sys, main; sys.argv = ['main.py', '--m', '0.01']; "
                 "sys.exit(main.parse_args().min_position != 0.01)")
        expect("neyts mode: '--m' still abbreviates --min-position", subprocess.run(
            [sys.executable, "-c", probe], cwd=ROOT).returncode == 0)
        expect("command line run writes all CSV and PNG files", run.returncode == 0
               and {"results.csv", "angular_air.csv", "angular_air.png", "sweep_fh.csv",
                    "sweep_fh.png", "sweep_thickness.csv", "sweep_thickness.png",
                    "run_info.json"} <= names)
        ks = cli("--mode", "device", "--stack", str(as_json), "--convention", "kspace",
                 "--no-thickness-sweep", "--outdir", tmp)
        header = (Path(tmp) / "results.csv").read_text().splitlines()[0]
        expect("command line, --convention kspace: runs and writes its five classes",
               ks.returncode == 0 and all(k in header for k in
                                          ("absorption", "guided", "evanescent")))


def windows_brute_force():
    print("\n   waveguide / SPP windows vs. dense real-axis integration (lossy stacks)")
    for name, data in (("example-like", base()), ("ITO 600 nm", edited(ITO={"d_nm": 600}))):
        p, d_e, n_air = build_params(Stack.from_mapping(data), 630, D.Numerics())
        dev = D.Device(p, d_e, [0.5], n_air)
        k_te, k_tm, _ = dev.boundaries()
        error = 0.0
        for c, channel in enumerate(CHANNELS):
            upper = k_te if channel[0] == "TE" else k_tm
            if upper <= dev.k_rad:
                continue
            lines = {complex(n).real * dev.cav.k0 for n, _ in p.layers_plus + p.layers_minus}
            edges = sorted({dev.k_rad, upper, dev.cav.ke,
                            *(v for v in lines if dev.k_rad < v < upper)})
            edges = [v for v in edges if v <= upper]
            total = 0.0
            for a, b in zip(edges[:-1], edges[1:]):
                u = (np.arange(200000) + 0.5) / 200000
                k = a + (b - a) * (1 - np.cos(np.pi * u)) / 2
                w = (b - a) * np.pi * np.sin(np.pi * u) / 2 / 200000 * 2 * k
                total += dev.cav.total_density(k, dev.cav.coefficients(k), d_e, dev.z,
                                               channels=(channel,))[0] @ w
            error = max(error, abs(total - dev.window(dev.k_rad, upper, channel)[0]))
        check(f"{name}: waveguide window (TM end n_eff {k_tm / dev.cav.k0:.3f})", error, 1e-6)


def kspace_convention():
    print("\n   k-space convention (--convention kspace)")
    for name, data in (("example-like", base()), ("finite Al", base(outer_top=FINITE_AL)),
                       ("loss-free", lossless(400))):
        stk = Stack.from_mapping(data)
        ks = D.evaluate(stk, convention="kspace")[0]
        md = D.evaluate(stk)[0]
        check(f"{name}: closure", ks["closure"], D.CLOSURE_TOLERANCE)
        # both conventions split the same F; guided + evanescent covers what the
        # modes convention calls waveguide + SPP beyond the radiative region
        same = np.abs(ks["guided"] + ks["evanescent"]
                      - (md["waveguide"] + md["spp_abs"] - md["absorbed_radiative"]))
        check(f"{name}: guided + evanescent = waveguide + SPP (non-radiative)",
              np.max(same / md["F"]), 1e-9)
        p, d_e, n_air = build_params(stk, 630, D.Numerics())
        dev = D.Device(p, d_e, [0.5], n_air)
        k_g = np.real(p.n_plus) * dev.cav.k0
        x, w = np.polynomial.legendre.leggauss(400)
        top = np.arcsin(n_air / np.real(p.n_plus))
        theta = (x + 1) * top / 2
        k = k_g * np.sin(theta)
        density = np.array([reciprocity_density(p, d_e, 0.5 * d_e, "+", v) for v in k]).T
        cone = density @ (w * top / 2 * 2 * k_g ** 2 * np.sin(theta) * np.cos(theta))
        check(f"{name}: escape-cone power vs. plane waves",
              np.max(np.abs(ks["air"][:, 0] - cone)) / np.max(cone), 1e-6)
        fresnel = D.evaluate(stk, recycling=False, detail=False)[0]["air"]
        expect(f"{name}: glass-air interface only removes power (T_ga <= 1)",
               bool(np.all(fresnel <= ks["air"] + 1e-12)))
    # guided window on its own, against dense real-axis integration
    p, d_e, n_air = build_params(Stack.from_mapping(base()), 630, D.Numerics())
    dev = D.Device(p, d_e, [0.5], n_air)
    error = 0.0
    for c, channel in enumerate(CHANNELS):
        edges = sorted({dev.k_rad, dev.cav.ke, *(complex(n).real * dev.cav.k0
                        for n, _ in p.layers_plus + p.layers_minus
                        if dev.k_rad < complex(n).real * dev.cav.k0 < dev.cav.ke)})
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            u = (np.arange(200000) + 0.5) / 200000
            k = a + (b - a) * (1 - np.cos(np.pi * u)) / 2
            wk = (b - a) * np.pi * np.sin(np.pi * u) / 2 / 200000 * 2 * k
            total += dev.cav.total_density(k, dev.cav.coefficients(k), d_e, dev.z,
                                           channels=(channel,))[0] @ wk
        error = max(error, abs(total - dev.window(dev.k_rad, dev.cav.ke, channel)[0]))
    check("example-like: guided window vs. dense real-axis integration", error, 1e-6)


def sensitivity_option3():
    print("\n   option 3 (sensitivity): consistency with option 2, workbook, apps")
    from microcavity import sensitivity as S, workbook as W, webapps
    base = S.load_baseline()
    one = S.compute(base, wavelengths=np.array([630.0]))
    ref = D.combine(D.evaluate(base, detail=False, theta=np.radians(S.THETA)), 2 / 3)
    check("single wavelength = option 2 (eta_out and angular pattern)",
          max(abs(one["metrics"]["eta_out_air"] - ref["eta_out"]),
              float(np.max(np.abs(one["angular"] - ref["angular"])))), 1e-12)
    a = S.compute(base, wavelengths=S.WAVELENGTHS[::5])
    b = S.compute(S.with_indices(base, S.indices_of(base)), wavelengths=S.WAVELENGTHS[::5])
    check("indices set to their own values change nothing",
          max(abs(a["metrics"][k] - b["metrics"][k]) for k in a["metrics"]), 0.0)
    try:
        S.with_indices(base, {"EML": (1.8, 0.1)})
        expect("rejects an absorbing emitter (EML k > 0)", False)
    except StackError:
        expect("rejects an absorbing emitter (EML k > 0)", True)
    with tempfile.TemporaryDirectory() as tmp:
        saved = W.FOLDER, W.PATH
        W.FOLDER, W.PATH = Path(tmp), Path(tmp) / "test.xlsx"
        try:
            W.save_run(a, "TEST-1", "validate")
            W.save_run(a, "TEST-1", "validate")          # replaced, not duplicated
            W.save_table("t", ["x"], [[1], [2]], run_id="TEST-1")
            from openpyxl import load_workbook
            wb = load_workbook(W.PATH, read_only=True)
            counts = {n: wb[n].max_row - 1 for n in ("runs", "angular", "spectra", "t")}
        finally:
            W.FOLDER, W.PATH = saved
    expect(f"workbook: one run, re-saving replaces its rows {counts}",
           counts == {"runs": 1, "angular": len(a["theta"]), "spectra": 8 * len(a["wavelengths"]), "t": 2})
    app = webapps.Interactive()
    state = {"indices": {r: {"n": v[0], "k": v[1]} for r, v in S.indices_of(base).items()}}
    app.log_queue.put = lambda item: None                # do not touch the real workbook
    reply = app.compute(state)
    expect("interactive app: baseline request returns 4 figures and metrics",
           len(reply["images"]) == 4 and abs(reply["metrics"]["eta_out_air"]
                                              - reply["baseline"]["eta_out_air"]) < 1e-15)
    same = S.distance_tables(a, a)
    check("distances: baseline vs. itself is 0 for every metric",
          max(abs(v) for t in same.values() for r in t["rows"] for v in r["values"]), 1e-12)
    x = np.arange(500, 700, 0.5)
    g = lambda c: np.exp(-((x - c) / 10) ** 2)
    check("distances: Wasserstein of a 3 nm shift is 3 nm", abs(S.distance(g(603), g(600), "wasserstein", x) - 3), 1e-6)
    check("distances: Euclidean = RMSE x sqrt(N)",
          abs(S.distance(g(603), g(600), "euclidean") - S.distance(g(603), g(600), "rmse") * np.sqrt(len(x))), 1e-12)
    check("distances: spectral angle of equal shapes, different scale, is 0",
          S.distance(2 * g(600), g(600), "spectral_angle"), 1e-9)
    from microcavity import tfb_oxidation as T
    nk = T.load_nk()
    check("TFB: mixing gives pristine at x = 0 and the full case at x = 1",
          max(np.max(np.abs(T.mixed_index(nk, "A", 0) - nk["pristine"])),
              np.max(np.abs(T.mixed_index(nk, "B", 1) - nk["B"]))), 1e-12)
    check("TFB: light oxidation (case C) is x = 0.0332 of case A",
          np.max(np.abs(T.mixed_index(nk, "A", T.LIGHT_X) - nk["C"])), 2e-4)
    stk = T.stack_for(base, nk, "A", 0.5)
    m = T.mixed_index(nk, "A", 0.5)[list(nk["wl"]).index(630.0)]
    n, k = S.indices_of(stk, 630.0)["HTL"]
    check("TFB: dispersive stack holds the mixed n, k at 630 nm", abs(n + 1j * k - m), 1e-12)
    run = subprocess.run([sys.executable, str(ROOT / "main.py"), "--mode", "sensitivity", "-h"],
                         cwd=ROOT, capture_output=True, text=True)
    expect("command line: --mode sensitivity -h", run.returncode == 0 and "--serve" in run.stdout)


def count_roots(structure, k0, pol, low, high):
    """Zeros of 1/t inside [low, high] x [-0.003, 0.8]i by the argument principle."""
    n_in, layers, n_out = structure
    corners = [low - 0.003j, high - 0.003j, high + 0.8j, low + 0.8j, low - 0.003j]
    for points in (4000, 16000, 64000, 256000):
        path = np.concatenate([np.linspace(a, b, points, endpoint=False)
                               for a, b in zip(corners[:-1], corners[1:])] + [corners[:1]])
        f = 1 / stack(n_in, layers, n_out, k0, path * k0, pol)[1]
        turn = np.angle(f[1:] / f[:-1])
        if np.abs(turn).max() < 0.7:
            return int(round(turn.sum() / (2 * np.pi)))
    return None


def random_device(rng):
    def material(p_metal):
        if rng.random() < p_metal:
            return float(rng.uniform(0.05, 1.5)), float(rng.uniform(2, 8))
        loss = 0.0 if rng.random() < 0.5 else float(10 ** rng.uniform(-4, -1))
        return float(rng.uniform(1.3, 2.4)), loss

    def side(tag):
        return [L(f"{tag}{i}", float(10 ** rng.uniform(0, 2.7)), *material(0.15))
                for i in range(rng.integers(0, 4))]

    below, above = side("a"), side("b")
    emitter = L("EML", float(rng.uniform(3, 150)), float(rng.uniform(1.4, 2.5)), emitter=True)
    choice = rng.random()
    if choice < 0.65:
        top = M("m", *material(1.0))
    elif choice < 0.85:
        top = M("m", *material(1.0), d_nm=float(rng.uniform(5, 80)),
                beyond=M("x", float(rng.uniform(1, 1.7))))
    else:
        top = M("t", float(rng.uniform(1, 2.0)))
    return base(layers=below + [emitter] + above, outer_top=top,
                substrate=M("g", float(rng.uniform(1.42, 1.9))),
                wavelength_nm=float(rng.uniform(430, 700)),
                emitter_position=float(rng.uniform(0.03, 0.97)))


def random_stress(count=40):
    print(f"\n   {count} random device stacks (largest value over all of them)")
    rng = np.random.default_rng(1)
    worst = dict.fromkeys(("closure", "negative", "converge", "wave"), 0.0)
    missed = 0
    for _ in range(count):
        data = random_device(rng)
        parts, F, res = fractions(data)
        other, F2, _ = fractions(data, numerics=D.Numerics(120, 48, 800, atol=1e-9,
                                                           reach=2.0))
        worst["closure"] = max(worst["closure"], res["closure"])
        worst["negative"] = max(worst["negative"], -parts.min(),
                                -res["absorbed_radiative"].min())
        worst["converge"] = max(worst["converge"], np.abs(other - parts).max(),
                                np.abs(F2 / F - 1).max())
        p, d_e, n_air = build_params(Stack.from_mapping(data), data["wavelength_nm"],
                                     D.Numerics())
        position = data["emitter_position"]
        dev = D.Device(p, d_e, [position], n_air)
        kappa = np.real(p.n_plus) * dev.cav.k0 * np.array([0.05, 0.5, 0.8, 0.97])
        ours = dev.transmitted(kappa, dev.cav.coefficients(kappa))[:, 0, :]
        ref = np.array([reciprocity_density(p, d_e, position * d_e, "+", k)
                        for k in kappa]).T
        worst["wave"] = max(worst["wave"], np.abs(ours - ref).max() / ref.max())
        layers = (list(p.layers_minus)[::-1] + [(dev.cav.n_e, d_e)] + list(p.layers_plus))
        ns = [p.n_minus, p.n_plus] + [n for n, _ in layers]
        low = dev.k_rad / dev.cav.k0 + 0.004
        high = 2 * max(abs(np.real(n)) for n in ns) - 0.0071
        for pol in ("TE", "TM"):
            roots = count_roots((p.n_minus, layers, p.n_plus), dev.cav.k0, pol, low, high)
            found = sum(m.pol == pol and low < m.n_eff.real < high
                        and -0.003 < m.n_eff.imag < 0.8 for m in res["modes"])
            missed += roots != found
    check("closure |sum of parts / F - 1|", worst["closure"], D.CLOSURE_TOLERANCE)
    check("most negative part or absorption", worst["negative"], 1e-9)
    check("change on grid x2 and path end x2", worst["converge"], 1e-3)
    check("transmitted density vs. plane wave", worst["wave"], 1e-9)
    check("mode search vs. argument principle (disagreements)", float(missed), 0.0)


def dipole_on_a_face():
    print("\n   dipole on a loss-free face with the metal a thin spacer away")
    for spacer in (0.5, 3.0):
        data = base(layers=[L("spacer", spacer, 1.7), L("QD", 20, 1.9, emitter=True),
                            L("TFB", 30, 1.7)])
        on, near = (fractions({**data, "emitter_position": x})[1] for x in (0.0, 1e-4))
        # F ~ 1 / (distance to metal)^3, so moving 0.002 nm changes it slightly
        check(f"spacer {spacer} nm: F(position 0) -> F(position 1e-4)",
              np.max(np.abs(on / near - 1)), 1.5 * 3 * 0.002 / spacer)


def real_axis_total(p, nearest):
    """Fig. 11's F by dense quadrature on real kappa: no bent path, no real tail
    cutoff rule. `nearest` is the distance to the nearest absorber."""
    cav = Cavity(p)
    d = cav.thickness(p.fig11_thickness)
    z = p.fig11_position * d
    top = 20 / nearest
    marks = [abs(np.real(n)) * cav.k0 for n in (p.n_plus, p.n_minus, p.n_e)]
    marks += [4 * cav.k0, 50 * cav.k0]
    edges = sorted({0.0, top, *(m for m in marks if 0 < m < top)})
    total = 0.0
    u = (np.arange(200000) + 0.5) / 200000
    for a, b in zip(edges[:-1], edges[1:]):
        k = a + (b - a) * (1 - np.cos(np.pi * u)) / 2
        w = (b - a) * np.pi * np.sin(np.pi * u) / len(u) * k
        total += cav.total_density(k, cav.coefficients(k), d, z)[0] @ w
    return float(total)


def neyts_near_absorbers():
    print("\n   neyts mode, Fig. 11 with the dipole on or near a face, absorber close by")
    paper = lambda **kw: Params(**{**make_reference.PINNED, **kw})
    d = Cavity(paper()).thickness(0.73)

    def beyond(metal_at, position=1.0):
        p = paper(layers_plus=[(1.5, metal_at)], n_plus=1 + 6j, n_minus=1.5 + 3e-3j,
                  fig11_position=position)
        return p, (1 - position) * d + metal_at

    cases = {"metal 0.5 nm beyond the face": beyond(0.5),
             "metal 3 nm beyond the face": beyond(3.0),
             "metal 3 nm beyond, dipole 0.02 nm inside": beyond(3.0, 0.9999),
             "paper structure, 0.19 nm from the Al": (paper(fig11_position=0.001),
                                                      0.001 * d)}
    for name, (p, nearest) in cases.items():
        F = quantities.angular_pattern(p, n_angles=11)["F"]
        check(f"{name}: F = {F:.4g}", abs(F / real_axis_total(p, nearest) - 1), 1e-8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        radiative = quantities.angular_pattern(paper(fig11_position=0.0), n_angles=11)
        other = quantities.angular_pattern(paper(fig11_position=0.0, q_radiative=0.0),
                                           n_angles=11)
    expect("dipole on the Al: F = inf, warned, radiative P/F = 0",
           np.isinf(radiative["F"]) and len(caught) == 2
           and np.all(radiative["TE"] == 0) and np.all(radiative["TM"] == 0))
    expect("dipole on the Al, q_radiative = 0: pattern still finite and non-zero",
           np.all(np.isfinite(other["TE"] + other["TM"])) and other["TE"].max() > 0)
    lossfree = paper(n_minus=6j, fig11_position=0.0)
    F = quantities.angular_pattern(lossfree, n_angles=11)["F"]
    res = D.evaluate(neyts_stack(lossfree, 0.73, 0.0), detail=False)[0]
    check(f"dipole on a loss-free metal: finite F = {F:.4f}, same in device mode",
          abs(float(D.channel_weights(2 / 3) @ res["F"][:, 0]) / F - 1), 1e-8)


def run():
    """Run everything; returns the list of failures."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        for part in (neyts_unchanged, reduction, invariance, uniform_medium,
                     energy_conservation, convergence, plane_wave_checks,
                     incoherent_substrate, windows_brute_force, consistency,
                     dipole_on_a_face, neyts_near_absorbers, kspace_convention,
                     sensitivity_option3,
                     input_errors,
                     random_stress):
            part()
    for message in sorted({str(w.message) for w in caught}):
        print("  warning:", message)
        FAILED.append(("warning", message))
    print("\nDevice-mode and regression failures:", FAILED or "none")
    return FAILED


if __name__ == "__main__":
    raise SystemExit(1 if run() else 0)
