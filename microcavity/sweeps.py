"""Thickness and f_h sweeps of the device mode."""
import numpy as np

from . import device as D
from .stackfile import StackError


def axis_values(spec, stk):
    """Thickness values (nm) of a sweep axis {layer, min, max, step}."""
    if not isinstance(spec, dict) or set(spec) != {"layer", "min", "max", "step"}:
        raise StackError(f"a sweep axis needs layer, min, max and step (got {spec!r})")
    stk.layer_index(spec["layer"])
    try:
        low, high, step = (float(spec[k]) for k in ("min", "max", "step"))
    except (TypeError, ValueError):
        raise StackError(f"sweep {spec['layer']}: min, max, step must be numbers") from None
    if not (0 <= low <= high < np.inf and step > 0):
        raise StackError(f"sweep {spec['layer']}: need 0 <= min <= max and step > 0")
    count = int(np.floor((high - low) / step + 1e-9)) + 1
    if count > 1000:
        raise StackError(f"sweep {spec['layer']}: {count} points; use a larger step")
    return low + step * np.arange(count)


def thickness_sweep(stk, x_spec, y_spec, f_h=None, progress=False, **options):
    """eta_out and F on a grid of two layer thicknesses, shape (len(y), len(x)).

    options are passed to device.evaluate (positions, spectrum, numerics, ...).
    """
    x, y = axis_values(x_spec, stk), axis_values(y_spec, stk)
    if x_spec["layer"] == y_spec["layer"]:
        raise StackError("the two sweep axes must be different layers")
    f_h = stk.data["f_h"] if f_h is None else f_h
    eta, F = np.empty((len(y), len(x))), np.empty((len(y), len(x)))
    for j, thick_y in enumerate(y):
        for i, thick_x in enumerate(x):
            changed = stk.with_thickness({x_spec["layer"]: thick_x, y_spec["layer"]: thick_y})
            res = D.combine(D.evaluate(changed, detail=False, **options), f_h)
            eta[j, i], F[j, i] = res["eta_out"], res["F"]
        if progress and (j + 1) % max(len(y) // 5, 1) == 0:
            print(f"  thickness sweep: row {j + 1}/{len(y)}")
    return {"x": x, "y": y, "x_layer": x_spec["layer"], "y_layer": y_spec["layer"],
            "eta_out": eta, "F": F, "f_h": f_h}


def fh_sweep(results, n=101, parts=D.PARTS):
    """eta_out and the breakdown against f_h, from device.evaluate results.

    No new optics: the dipole orientations are computed separately already.
    """
    f_h = np.linspace(0, 1, n)
    rows = [D.combine(results, value) for value in f_h]
    out = {"f_h": f_h}
    for key in ("eta_out", "F", *parts):
        out[key] = np.array([row[key] for row in rows])
    return out
