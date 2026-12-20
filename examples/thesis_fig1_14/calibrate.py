#!/usr/bin/env python3
"""Which literature ("normative") values reproduce thesis Fig. 1.14 b and d?

The thesis fixes the indices of Fig. 1.14a (glass 1.5, ITO ~1.9, PEDOT:PSS 1.5,
TFB 1.7, QDs 1.8, ZnMgO 1.6) but not the metal data, the QD, PEDOT:PSS and ITO
thicknesses, absorption in the films, or how glass-to-air is counted. Every
combination of the candidate values below is run; each is scored against the
digitized figures. This is a calibration: several combinations can fit equally
well, and the script reports how many do.

    python examples/thesis_fig1_14/calibrate.py               # about 20 min on 10 cores
    python examples/thesis_fig1_14/calibrate.py --grid refine # around the best values, 1 min
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / "thesis_fig1_14" / "data"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import compare                                                     # noqa: E402
from microcavity.stackfile import Stack                            # noqa: E402

# Candidate values. Metals: refractiveindex.info database at 630 nm.
METALS = {
    "Al Rakic 1995": (1.4303, 7.5081),
    "Al Rakic 1998 LD": (1.3267, 7.2722),
    "Al McPeak 2015": (1.1363, 6.6631),
    "Ag Johnson-Christy 1972": (0.0569, 4.2543),
    "Ag McPeak 2015": (0.0511, 4.2931),
}
CANDIDATES = {
    "metal": list(METALS),
    "qd_nm": [15, 20, 25, 30, 35, 40],            # thesis devices: QDs 30, QRs 15 nm
    "pedot_nm": [20, 30, 40],                     # thesis devices: 30 nm
    "pedot_k": [0.0, 0.01, 0.03],                 # not given in the thesis
    "ito_nm": [100, 120, 150],                    # thesis devices: 100 nm
    "ito_n": [1.9, 1.785],                        # thesis Fig. 1.14a; Koenig 2014
    "eta": ["kspace", "fresnel", "recycling"],    # glass-to-air treatment
}

# Second pass around the best values of the first; values outside the thesis's
# own devices (QD < 15 nm, ITO < 100 nm) are allowed here but flagged in the report.
REFINE = {
    "metal": ["Al Rakic 1995", "Al Rakic 1998 LD"],
    "qd_nm": [10, 12.5, 15, 17.5, 20],
    "pedot_nm": [30, 35, 40, 45, 50, 60],
    "pedot_k": [0.0],
    "ito_nm": [80, 90, 100, 110, 120],
    "ito_n": [1.785],
    "eta": ["kspace"],
}


def stack_for(c, etl=90, htl=32):
    n, k = METALS[c["metal"]]
    return {
        "wavelength_nm": 630,
        "outer_top": {"name": c["metal"].split()[0], "n": n, "k": k},
        "layers": [
            {"name": "ZnMgO", "d_nm": etl, "n": 1.6, "k": 0},
            {"name": "QD", "d_nm": c["qd_nm"], "n": 1.8, "k": 0, "emitter": True},
            {"name": "TFB", "d_nm": htl, "n": 1.7, "k": 0},
            {"name": "PEDOT:PSS", "d_nm": c["pedot_nm"], "n": 1.5, "k": c["pedot_k"]},
            {"name": "ITO", "d_nm": c["ito_nm"], "n": c["ito_n"], "k": 0.0032},
        ],
        "substrate": {"name": "glass", "n": 1.5, "k": 0},
        "outer_bottom": {"name": "air", "n": 1.0, "k": 0},
        "emitter_position": 0.5,
        "f_h": 0.6667,
    }


def score(c, step):
    etl, htl, thesis, fig_d = compare.load_digitized()
    pick = lambda v: v[(np.round(v - v[0]) % step) == 0]
    etl_s, htl_s = pick(etl), pick(htl)
    thesis_s = thesis[np.ix_(np.isin(htl, htl_s), np.isin(etl, etl_s))]
    stk = Stack.from_mapping(stack_for(c))
    model = compare.model_map(stk, "ZnMgO", "TFB", etl_s, htl_s, eta_mode=c["eta"])
    j, i = np.unravel_index(np.argmax(model), model.shape)
    at = stk.with_thickness({"ZnMgO": etl_s[i], "TFB": htl_s[j]})
    f_h = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    rows = [int(np.argmin(np.abs(fig_d["f_h"] - v))) for v in f_h]
    parts, _ = compare.breakdown(at, f_h, c["eta"])
    m = compare.metrics(model, thesis_s, etl_s, htl_s, parts,
                        {k: fig_d[k][rows] for k in compare.THESIS_PARTS})
    return {**c, "map_rms": m["map_rms"], "d_rms": m["d_rms"],
            "score": float(np.hypot(m["map_rms"], m["d_rms"])),
            "peak": m["model_peak"], "peak_etl": m["model_peak_at"][0],
            "peak_htl": m["model_peak_at"][1],
            "eta_2_3": float(parts["air"][2]), "eta_1": float(parts["air"][3])}


def _job(args):
    return score(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=12, help="map grid step (nm, even)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--grid", choices=["full", "refine"], default="full")
    ap.add_argument("--out", help="CSV file (default: output/thesis_fig1_14/data/)")
    a = ap.parse_args()
    grid = CANDIDATES if a.grid == "full" else REFINE
    a.out = a.out or str(OUT / f"calibration_{a.grid}.csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    print(f"{len(combos)} combinations, map step {a.step} nm, {a.workers} workers")
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(_job, [(c, a.step) for c in combos], chunksize=8)
    rows.sort(key=lambda r: r["score"])
    with open(a.out, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f} s; all results in {a.out}")
    best = rows[0]["score"]
    near = [r for r in rows if r["score"] <= 1.2 * best]
    print(f"best score {best:.4f}; {len(near)} combinations within 20 % of it")
    print(json.dumps(rows[:10], indent=0)[:4000])


if __name__ == "__main__":
    main()
