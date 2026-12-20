"""Layer stacks of the device mode: reading, checking, and turning into Params.

A stack is a mapping with the keys of a --stack file (see README). Layers run
from the metal (Al) side to the air side. The complex index is n + i k, k >= 0
meaning absorption (time dependence exp(-i omega t), as in the neyts mode).
"""
import copy
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import Params


class StackError(ValueError):
    """A problem in the user's input; the message says what to change."""


REQUIRED = ("wavelength_nm", "outer_top", "layers", "substrate", "outer_bottom",
            "emitter_position", "f_h")
OPTIONAL = ("wavelengths_nm", "sweep", "reference")


def read_stack_file(path):
    path = Path(path)
    if not path.is_file():
        raise StackError(f"stack file not found: {path}")
    text = path.read_text()
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as err:
            raise StackError(f"{path}: invalid JSON: {err}") from None
    try:
        import yaml
        load = yaml.safe_load
    except ImportError:
        try:
            from ruamel.yaml import YAML
            load = YAML(typ="safe", pure=True).load
        except ImportError:
            raise StackError("reading YAML needs PyYAML or ruamel.yaml "
                             "(pip install pyyaml), or use a .json file") from None
    try:
        return load(text)
    except Exception as err:             # the two parsers raise different types
        raise StackError(f"{path}: invalid YAML: {err}") from None


def _number(value, where, minimum=None):
    try:
        if isinstance(value, bool):
            raise TypeError
        x = float(value)
    except (TypeError, ValueError):
        raise StackError(f"{where} must be a number (got {value!r})") from None
    if not math.isfinite(x) or (minimum is not None and x < minimum):
        raise StackError(f"{where} must be finite and >= {minimum} (got {value!r})")
    return x


def _keys(mapping, where, required, optional=()):
    if not isinstance(mapping, dict):
        raise StackError(f"{where} must be a mapping (got {mapping!r})")
    missing = [k for k in required if k not in mapping]
    unknown = [k for k in mapping if k not in required and k not in optional]
    if missing or unknown:
        raise StackError(f"{where}: missing keys {missing}, unknown keys {unknown}")


@dataclass
class Stack:
    data: dict          # the checked input mapping

    # --- construction ------------------------------------------------------
    @classmethod
    def from_mapping(cls, data):
        data = copy.deepcopy(data)
        _keys(data, "stack", REQUIRED, OPTIONAL)
        grid = data.get("wavelengths_nm")
        if grid is not None:
            grid = [_number(v, "wavelengths_nm", 1e-9) for v in grid]
            if len(grid) < 2 or any(b <= a for a, b in zip(grid, grid[1:])):
                raise StackError("wavelengths_nm must hold at least two increasing values")
            data["wavelengths_nm"] = grid
        data["wavelength_nm"] = _number(data["wavelength_nm"], "wavelength_nm", 1e-9)

        def material(m, where, extra=(), optional=()):
            _keys(m, where, ("name", "n", "k") + extra, optional)
            m["name"] = str(m["name"])
            for key in ("n", "k"):
                label = f"{where} ({m['name']}) {key}"
                if isinstance(m[key], (list, tuple)):
                    if grid is None or len(m[key]) != len(grid):
                        raise StackError(f"{label}: a list needs one value per "
                                         "entry of wavelengths_nm")
                    m[key] = [_number(v, label, 0) for v in m[key]]
                else:
                    m[key] = _number(m[key], label, 0)
            n, k = np.atleast_1d(m["n"]), np.atleast_1d(m["k"])
            if np.any((n == 0) & (k == 0)):
                raise StackError(f"{where} ({m['name']}): n and k cannot both be 0")

        if not isinstance(data["layers"], list) or not data["layers"]:
            raise StackError("layers must be a non-empty list")
        for i, layer in enumerate(data["layers"]):
            material(layer, f"layers[{i}]", ("d_nm",), ("emitter",))
            layer["d_nm"] = _number(layer["d_nm"], f"layers[{i}] d_nm", 0)
            if not isinstance(layer.get("emitter", False), bool):
                raise StackError(f"layers[{i}] emitter must be true or false")
        emitters = [l for l in data["layers"] if l.get("emitter", False)]
        if len(emitters) != 1:
            raise StackError(f"exactly one layer must have 'emitter: true' "
                             f"(found {len(emitters)})")
        emitter = emitters[0]
        if np.any(np.atleast_1d(emitter["k"]) != 0):
            raise StackError(f"the emitter layer ({emitter['name']}) must have k = 0")
        if np.any(np.atleast_1d(emitter["n"]) <= 0):
            raise StackError(f"the emitter layer ({emitter['name']}) needs n > 0")
        if emitter["d_nm"] <= 0:
            raise StackError(f"the emitter layer ({emitter['name']}) needs d_nm > 0")

        top = data["outer_top"]
        material(top, "outer_top", optional=("d_nm", "beyond"))
        if ("d_nm" in top) != ("beyond" in top):
            raise StackError("outer_top: a finite metal needs both d_nm and beyond")
        if "d_nm" in top:
            top["d_nm"] = _number(top["d_nm"], "outer_top d_nm", 0)
            material(top["beyond"], "outer_top beyond")
        for key in ("substrate", "outer_bottom"):
            material(data[key], key)
            if np.any(np.atleast_1d(data[key]["k"]) != 0):
                raise StackError(f"{key} must have k = 0 (it is treated as transparent)")
            if np.any(np.atleast_1d(data[key]["n"]) <= 0):
                raise StackError(f"{key} needs n > 0")

        data["emitter_position"] = _number(data["emitter_position"], "emitter_position", 0)
        data["f_h"] = _number(data["f_h"], "f_h", 0)
        if data["emitter_position"] > 1 or data["f_h"] > 1:
            raise StackError("emitter_position and f_h must lie between 0 and 1")
        if data.get("sweep") is not None:
            _keys(data["sweep"], "sweep", (), ("x", "y"))
        points = data.get("reference") or []
        if not isinstance(points, list):
            raise StackError("reference must be a list of {f_h, eta_out, label}")
        for i, point in enumerate(points):
            _keys(point, f"reference[{i}]", ("f_h", "eta_out"), ("label",))
            for key in ("f_h", "eta_out"):
                point[key] = _number(point[key], f"reference[{i}] {key}", 0)
        return cls(data)

    # --- access ------------------------------------------------------------
    @property
    def layers(self):
        return self.data["layers"]

    @property
    def emitter_index(self):
        return next(i for i, l in enumerate(self.layers) if l.get("emitter", False))

    @property
    def emitter(self):
        return self.layers[self.emitter_index]

    def layer_index(self, name):
        found = [i for i, l in enumerate(self.layers) if l["name"] == name]
        if len(found) != 1:
            names = [l["name"] for l in self.layers]
            raise StackError(f"layer name {name!r} must occur exactly once in {names}")
        return found[0]

    def with_thickness(self, changes):
        """Copy with {layer name: d_nm} applied."""
        data = copy.deepcopy(self.data)
        for name, d in changes.items():
            i = self.layer_index(name)
            if i == self.emitter_index and d <= 0:
                raise StackError("the emitter thickness must stay above 0")
            data["layers"][i]["d_nm"] = float(d)
        return Stack(data)

    def index(self, material, wavelength):
        """Complex index n + i k of a material mapping at one wavelength."""
        grid = self.data.get("wavelengths_nm")
        parts = []
        for key in ("n", "k"):
            value = material[key]
            if isinstance(value, list):
                if not grid[0] - 1e-9 <= wavelength <= grid[-1] + 1e-9:
                    raise StackError(f"{material['name']}: no {key} at {wavelength:.1f} nm "
                                     f"(table covers {grid[0]}-{grid[-1]} nm)")
                value = float(np.interp(wavelength, grid, value))
            parts.append(value)
        return complex(*parts)

    @property
    def has_dispersion(self):
        top = self.data["outer_top"]
        materials = self.layers + [top, self.data["substrate"], self.data["outer_bottom"]]
        if "beyond" in top:
            materials.append(top["beyond"])
        return any(isinstance(m[k], list) for m in materials for k in ("n", "k"))


def simplify_side(layers, n_out):
    """Drop what cannot change the optics: 0 nm layers, interfaces between equal
    indices, and layers with the index of the half-infinite medium behind them.

    layers: [(n, d), ...] ordered from the emitting layer outwards.
    """
    merged = []
    for n, d in layers:
        if d == 0:
            continue
        if merged and merged[-1][0] == n:
            merged[-1] = (n, merged[-1][1] + d)
        else:
            merged.append((n, d))
    while merged and merged[-1][0] == n_out:
        merged.pop()
    return merged


def build_params(stack, wavelength, numerics, simplify=True):
    """(Params, d_e, n_air). "+" is the substrate side, "-" the metal side."""
    i = stack.emitter_index
    index = lambda m: stack.index(m, wavelength)
    film = lambda part: [(index(l), l["d_nm"]) for l in part]
    minus = film(stack.layers[:i][::-1])
    plus = film(stack.layers[i + 1:])
    top = stack.data["outer_top"]
    if "d_nm" in top:
        minus.append((index(top), top["d_nm"]))
        n_minus = index(top["beyond"])
    else:
        n_minus = index(top)
    n_plus = index(stack.data["substrate"])
    if simplify:
        minus, plus = simplify_side(minus, n_minus), simplify_side(plus, n_plus)
    p = Params(wavelength=wavelength, n_e=index(stack.emitter).real, n_plus=n_plus,
               n_minus=n_minus, layers_plus=plus, layers_minus=minus,
               n_ramp=numerics.n_ramp, n_panel=numerics.n_panel,
               n_evanescent=numerics.n_evanescent)
    return p, stack.emitter["d_nm"], index(stack.data["outer_bottom"]).real


def load_spectrum(path, n_points=21):
    """[(wavelength_nm, weight)] from a two-column CSV; weights sum to 1.

    The intensity column is used as the relative number of photons per nm.
    Tables with more than n_points rows are integrated into n_points bins.
    """
    path = Path(path)
    if not path.is_file():
        raise StackError(f"spectrum file not found: {path}")
    rows = []
    with path.open(newline="") as handle:
        for number, row in enumerate(csv.reader(handle), 1):
            if not row or row[0].lstrip().startswith("#"):
                continue
            try:
                rows.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                if rows:
                    raise StackError(f"{path}, line {number}: expected "
                                     "'wavelength_nm,intensity'") from None
    if not rows:
        raise StackError(f"{path}: no numeric rows")
    wl, power = np.array(sorted(rows)).T
    if np.any(wl <= 0) or np.any(power < 0) or not power.sum() > 0:
        raise StackError(f"{path}: wavelengths must be > 0 and intensities >= 0, not all 0")
    if len(wl) == 1:
        return [(float(wl[0]), 1.0)]
    if np.any(np.diff(wl) <= 0):
        raise StackError(f"{path}: repeated wavelengths")
    if len(wl) <= n_points:                      # trapezoidal weights
        step = np.diff(wl)
        width = (np.concatenate([[0], step]) + np.concatenate([step, [0]])) / 2
        weight = power * width
    else:
        used = np.nonzero(power > 1e-3 * power.max())[0]
        lo, hi = wl[max(used[0] - 1, 0)], wl[min(used[-1] + 1, len(wl) - 1)]
        edges = np.linspace(lo, hi, n_points + 1)
        fine = [np.linspace(a, b, 41) for a, b in zip(edges[:-1], edges[1:])]
        values = [np.interp(x, wl, power) for x in fine]
        weight = np.array([np.trapezoid(v, x) for x, v in zip(fine, values)])
        wl = np.array([np.trapezoid(v * x, x) / w if w > 0 else x.mean()
                       for x, v, w in zip(fine, values, weight)])
    keep = weight > 0
    weight = weight[keep] / weight[keep].sum()
    return [(float(a), float(b)) for a, b in zip(wl[keep], weight)]
