"""All numbers behind the figures and tables of the PIERS 2027 appendix (about 2 minutes).

    python examples/PIERS2027/appendix_data.py [--workers 4]     # from the repository root

Everything is simulated: the baseline is the calibrated stack of
examples/thesis_fig1_14/calibrated.yaml, and the inversion is tested on synthetic records.
Writes output/PIERS2027/appendix_data.npz (arrays), appendix_numbers.json and CSV tables.
"""
import argparse
import copy
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")                   # one thread per worker process
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from microcavity import inversion as V, sensitivity as S  # noqa: E402

OUT = ROOT / "output" / "PIERS2027"
LAYERS = {"ETL": "ZnMgO", "EML": "QD", "HTL": "TFB", "HIL": "PEDOT:PSS", "ITO": "ITO"}
THETA = np.arange(0.0, 90.0, 0.5)
DN = np.array([-0.2, -0.15, -0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2])
K = np.array([0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05])
ETL_INDEX = (1.5, 1.6, 1.7, 1.8, 1.9, 2.0)
ETL_THICKNESS = (50.0, 60.0, 70.0, 84.0, 100.0, 120.0)
PRECISION = 0.005                                      # targeted, as a fraction of I(0)
METRICS = ("half_intensity_angle_deg", "eta_out_air", "I60_over_I0", "purcell_F")

# synthetic records: 41 patterns, 15 angles, time in units of the record length
TIMES = np.linspace(0, 1, 41)
ANGLES = np.arange(0.0, 71.0, 5.0)
AXES = {"ETL": (1.50, 1.75), "HTL": (1.55, 1.80)}
PRISTINE = np.array([1.60, 1.70])
MAX_RATE = [0.25, 0.25]                                # index units per record length
SCENARIOS = {"ETL only": (0.03, 0.0), "HTL only": (0.0, -0.03), "compensating": (0.03, -0.04)}


def run(job):
    """One engine run; job = {layer: {"dn": .., "k": .., "n": .., "d_nm": ..}}."""
    base = S.load_baseline()
    data = copy.deepcopy(base.data)
    for role, change in job.items():
        layer = data["layers"][base.layer_index(LAYERS[role])]
        for key, value in change.items():
            if key == "dn":
                layer["n"] += value
            else:
                layer[key] = value
    r = S.compute(S.Stack.from_mapping(data), theta=THETA)
    return r["angular_norm"], [r["metrics"][m] for m in METRICS]


def merged(a, b):
    out = {role: dict(change) for role, change in a.items()}
    for role, change in b.items():
        out.setdefault(role, {}).update(change)
    return out


def truth_of(scenario):
    """ETL index linear in time, HTL index saturating (1/e time 0.4)."""
    a, b = SCENARIOS[scenario]
    saturating = (1 - np.exp(-TIMES / 0.4)) / (1 - np.exp(-1 / 0.4))
    return PRISTINE + np.column_stack([a * TIMES, b * saturating])


def synthetic(job):
    """Invert one synthetic record; the same noise level is used for data and fit."""
    scenario, noise, seed, table = job
    truth = truth_of(scenario)
    clean, _ = table(truth)
    rng = np.random.default_rng(seed)
    data = clean + noise * rng.standard_normal(clean.shape) * (table.theta > 0)
    r = V.invert(TIMES, data, table, noise, step=0.005 if noise >= PRECISION else 0.0025,
                 start=(PRISTINE, 0.005), max_rate=MAX_RATE)
    return truth, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--records", type=int, default=40, help="synthetic records per case")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = [{}]
    jobs += [{r: {"dn": d}} for r in LAYERS for d in DN]
    jobs += [{r: {"k": k}} for r in ("ETL", "HTL", "HIL") for k in K]
    robust = [{"ETL": {"n": n}} for n in ETL_INDEX] + [{"ETL": {"d_nm": d}} for d in ETL_THICKNESS]
    start_robust = len(jobs)
    for case in robust:
        jobs.append(case)
        for role in LAYERS:
            for d in (-0.01, 0.01):
                change = {"n": case["ETL"]["n"] + d} if role == "ETL" and "n" in case["ETL"] else {"dn": d}
                jobs.append(merged(case, {role: change}))
    with ProcessPoolExecutor(args.workers) as pool:
        patterns, metrics = map(np.array, zip(*pool.map(run, jobs, chunksize=4)))
        table = V.PatternTable.build(AXES, np.arange(0.0, 90.0, 1.0), workers=args.workers)
        pick = np.isin(table.theta, ANGLES)
        diodes = V.PatternTable(AXES, ANGLES, table.nodes, table.values[..., np.append(pick, True)])
        cases = [(s, noise, seed, diodes) for noise in (PRECISION, 0.001)
                 for s in SCENARIOS for seed in range(args.records)]
        records = list(pool.map(synthetic, cases))

    # 1. one layer at a time, real part
    base, base_m = patterns[0], metrics[0]
    n_dn = len(LAYERS) * len(DN)
    oat = patterns[1:1 + n_dn].reshape(len(LAYERS), len(DN), -1)
    oat_m = metrics[1:1 + n_dn].reshape(len(LAYERS), len(DN), -1)
    up, down = list(DN).index(0.01), list(DN).index(-0.01)
    slope = (oat[:, up] - oat[:, down]) / 2                       # change of I/I0 per 0.01
    slope_m = (oat_m[:, up] - oat_m[:, down]) / 2
    # 2. absorption
    k_m = metrics[1 + n_dn:start_robust].reshape(3, len(K), -1)
    # 3. other ETL indices and thicknesses
    block = metrics[start_robust:].reshape(len(robust), 1 + 2 * len(LAYERS), -1)
    robust_angle = (block[:, 2::2, 0] - block[:, 1::2, 0]) / 2
    # 4. ETL-HTL map
    d_etl, d_htl = np.linspace(-0.05, 0.05, 401), np.linspace(-0.05, 0.05, 401)
    grid = np.array([[PRISTINE[0] + a, PRISTINE[1] + b] for a in d_etl for b in d_htl])
    reference, _ = table(PRISTINE)
    within70 = table.theta <= 70
    p, _ = table(grid)
    worst = np.abs(p - reference)[:, within70].max(axis=1).reshape(401, 401).astype(np.float32)
    pairs, pair_change = {}, []
    for a, b in ((0.02, 0.0), (0.0, 0.03), (0.0, -0.03), (0.02, -0.03), (0.02, 0.03)):
        q, eta = table(PRISTINE + [a, b])
        pairs[f"{a:+.2f}/{b:+.2f}"] = dict(largest_change=float(np.abs(q - reference).max()),
                                           half_angle=half_angle(table.theta, q[0]), eta_out=float(eta[0]))
        pair_change.append((q - reference)[0])
    # 5. synthetic records
    rms = lambda x: np.sqrt(np.mean(np.square(x), axis=0))
    summary = []
    for noise in (PRECISION, 0.001):
        for s in SCENARIOS:
            group = [(t, r) for (name, level, _, _), (t, r) in zip(cases, records) if name == s and level == noise]
            jump = lambda f: np.median([np.abs(np.diff(f(r), axis=0)).max(axis=0) for _, r in group], axis=0)
            summary.append(dict(
                scenario=s, noise=noise, records=len(group),
                rms_independent=rms(np.concatenate([r.independent - t for t, r in group])).tolist(),
                rms_path=rms(np.concatenate([r.path - t for t, r in group])).tolist(),
                largest_step_independent=jump(lambda r: r.independent).tolist(),
                largest_step_path=jump(lambda r: r.path).tolist(),
                largest_step_truth=np.abs(np.diff(group[0][0], axis=0)).max(axis=0).tolist(),
                end_change_truth=(group[0][0][-1] - PRISTINE).tolist(),
                end_change_path=np.mean([r.path[-1] - PRISTINE for _, r in group], axis=0).tolist(),
                band_coverage=np.mean([(t >= r.low) & (t <= r.high) for t, r in group], axis=(0, 1)).tolist(),
                band_width=np.mean([r.high - r.low for _, r in group], axis=(0, 1)).tolist(),
                fits_accepted=float(np.mean([r.fit_ok.mean() for _, r in group])),
                candidates=float(np.median([np.median(r.n_candidates) for _, r in group]))))
    example = {}
    for s in SCENARIOS:                                           # first record of each scenario
        t, r = records[[c[:3] for c in cases].index((s, PRECISION, 0))]
        example[s] = dict(truth=t, path=r.path, low=r.low, high=r.high, independent=r.independent)

    roles = list(LAYERS)
    slope_at_half = np.gradient(base, THETA)[np.argmin(np.abs(THETA - base_m[0]))]
    numbers = dict(
        baseline=dict(zip(METRICS, base_m.tolist())), slope_at_half_per_deg=float(slope_at_half),
        per_001={r: dict(half_angle_deg=float(slope_m[i, 0]), eta_points=float(100 * slope_m[i, 1]),
                         largest_pattern_change_percent=float(100 * np.abs(slope[i]).max()),
                         at_angle=float(THETA[np.abs(slope[i]).argmax()]),
                         dn_for_precision_half_angle=float(0.01 * PRECISION / abs(slope_at_half * slope_m[i, 0])),
                         dn_for_precision_pattern=float(0.01 * PRECISION / np.abs(slope[i]).max()))
                 for i, r in enumerate(roles)},
        finite={r: {f"{d:+.2f}": oat_m[i, j].tolist() for j, d in enumerate(DN)} for i, r in enumerate(roles)},
        absorption={r: {f"{k:g}": k_m[i, j].tolist() for j, k in enumerate(K)} for i, r in enumerate(("ETL", "HTL", "HIL"))},
        etl_index={f"{n:g}": dict(half_angle=float(block[i, 0, 0]), eta_out=float(block[i, 0, 1]),
                                  **dict(zip(roles, robust_angle[i].tolist()))) for i, n in enumerate(ETL_INDEX)},
        etl_thickness={f"{d:g}": dict(half_angle=float(block[len(ETL_INDEX) + i, 0, 0]), eta_out=float(block[len(ETL_INDEX) + i, 0, 1]),
                                      **dict(zip(roles, robust_angle[len(ETL_INDEX) + i].tolist()))) for i, d in enumerate(ETL_THICKNESS)},
        pairs=pairs, synthetic=summary)
    (OUT / "appendix_numbers.json").write_text(json.dumps(numbers, indent=1))
    np.savez_compressed(
        OUT / "appendix_data.npz", roles=roles, theta=THETA, base=base, dn=DN, oat=oat, oat_metrics=oat_m,
        slope=slope, k=K, k_metrics=k_m, etl_index=ETL_INDEX, etl_thickness=ETL_THICKNESS, robust_angle=robust_angle,
        map_etl=d_etl, map_htl=d_htl, map_worst=worst, times=TIMES,
        pair_names=list(pairs), pair_theta=table.theta, pair_change=np.array(pair_change),
        **{f"example_{s.replace(' ', '_')}_{k}": v for s, e in example.items() for k, v in e.items()})
    with open(OUT / "local_sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta_deg", "I_over_I0"] + [f"change_per_0.01_{r}" for r in roles])
        w.writerows(np.column_stack([THETA, base, slope.T]).round(8).tolist())
    with open(OUT / "synthetic_records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "time", "truth_ETL", "truth_HTL", "path_ETL", "path_HTL", "low_ETL", "low_HTL",
                    "high_ETL", "high_HTL", "independent_ETL", "independent_HTL"])
        for s, e in example.items():
            for i, t in enumerate(TIMES):
                w.writerow([s, round(t, 4)] + [round(float(x), 6) for k in ("truth", "path", "low", "high", "independent") for x in e[k][i]])
    print(json.dumps({k: numbers[k] for k in ("baseline", "slope_at_half_per_deg", "per_001", "pairs")}, indent=1))
    for k in ("etl_index", "etl_thickness"):
        print(k, *(f"\n  {n}: " + "  ".join(f"{a} {b:+.3f}" for a, b in d.items()) for n, d in numbers[k].items()))
    for s in summary:
        print({k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in s.items()})


def half_angle(theta, pattern):
    i = int(np.flatnonzero(pattern < 0.5)[0])
    return float(np.interp(0.5, [pattern[i], pattern[i - 1]], [theta[i], theta[i - 1]]))


if __name__ == "__main__":
    main()
