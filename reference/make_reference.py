#!/usr/bin/env python3
"""Reference outputs of Option 1 (--mode neyts), used by validate.py.

The stored files were made from the code as it was BEFORE the device mode was
added. Re-making them replaces that baseline, so it needs --force.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

NPZ = HERE / "option1.npz"
META = HERE / "option1.json"

# The neyts defaults as shipped when the baseline was made. Pinned here so that
# editing config.py (which you are meant to do) does not break the comparison.
PINNED = dict(wavelength=600.0, n_e=2.3, n_plus=1 + 0j, n_minus=1 + 6j,
              layers_plus=[], layers_minus=[], orientation="random", q_radiative=1.0,
              thickness_min=0.02, thickness_max=2.0, n_thickness=199, n_position=81,
              min_position=0.005, fig11_thickness=0.73, fig11_position=1.0,
              n_ramp=60, n_panel=24, n_evanescent=400)

# Configurations that are compared array by array.
ARRAY_CASES = {
    "default": {},
    "absorbing_stack": dict(n_minus=1.2 + 7j, n_e=2.0, orientation="30",
                            layers_plus=[(1.5, 100.0)], q_radiative=0.5,
                            n_thickness=12, n_position=9),
    "lossless": dict(n_minus=1.5, n_thickness=8, n_position=7),
    "thin_metal_film": dict(layers_minus=[(1.5, 20.0), (0.05 + 4j, 30.0)],
                            n_minus=1.5, n_thickness=8, n_position=7),
}

# Command lines whose figures and console output are compared byte by byte.
CLI_CASES = {
    "cli_default": [],
    "cli_overrides": ["--figures", "9", "11", "--n-e", "2.0", "--n-minus", "1.2+7j",
                      "--layers-plus", "1.5:100", "--orientation", "parallel",
                      "--n-thickness", "24", "--n-position", "13"],
    "cli_lossless": ["--figures", "11", "--n-minus", "1.5"],
}


def compute_arrays():
    from config import Params
    from microcavity import quantities

    out = {}
    for case, overrides in ARRAY_CASES.items():
        p = Params(**{**PINNED, **overrides})
        maps = quantities.contour_maps(p, progress=False)
        for key, value in maps.items():
            out[f"{case}/{key}"] = np.asarray(value)
        res = quantities.angular_pattern(p)
        for key in ("alpha", "TM", "TE", "F"):
            out[f"{case}/fig11_{key}"] = np.asarray(res[key])
        out[f"{case}/fig11_modes"] = np.array(
            [(pol == "TM", angle, power) for pol, angle, power in res["modes"]], float)
    return out


def pinned_arguments():
    """PINNED as command-line options; later options in a case override them."""
    out = ["--mode", "neyts"]
    for name, value in PINNED.items():
        option = "--" + name.replace("_", "-")
        if name.startswith("layers"):
            out.append(option)
        else:
            out += [option, str(value)]
    return out


def run_cli():
    """{case: {"stdout": text, "png": {name: sha256}}} from real main.py runs."""
    out = {}
    for case, args in CLI_CASES.items():
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), *pinned_arguments(), *args,
                 "--outdir", tmp],
                cwd=ROOT, capture_output=True, text=True, check=True)
            out[case] = {
                "stdout": run.stdout.replace(tmp, "<outdir>"),
                "png": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in sorted(Path(tmp).glob("*.png"))},
            }
    return out


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "machine": platform.machine(),
            "system": platform.system()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="replace the stored baseline")
    args = ap.parse_args()
    if (NPZ.exists() or META.exists()) and not args.force:
        raise SystemExit("reference files exist; use --force to replace the baseline")
    matplotlib.use("Agg")
    np.savez_compressed(NPZ, **compute_arrays())
    META.write_text(json.dumps({"environment": environment(), "cli": run_cli()},
                               indent=2))
    print("wrote", NPZ, "and", META)


if __name__ == "__main__":
    main()
