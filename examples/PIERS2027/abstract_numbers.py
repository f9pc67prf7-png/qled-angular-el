"""Numbers quoted in the PIERS 2027 abstract and sensitivity document.

One-at-a-time change of n (and k) of ETL, EML, HTL, HIL on the calibrated thesis
Fig. 1.14 stack; reports the half-intensity angle, eta_out and I(60)/I(0).

    python examples/PIERS2027/abstract_numbers.py        # from the repository root
Writes output/PIERS2027/sensitivity_numbers.csv and .json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from microcavity import sensitivity as S  # noqa: E402

OUT = ROOT / "output" / "PIERS2027"
THETA = np.arange(0.0, 90.0, 0.5)
DN = (-0.2, -0.1, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.1, 0.2)
K_VALUES = (0.005, 0.01, 0.02, 0.05)
KEYS = ("half_intensity_angle_deg", "eta_out_air", "I60_over_I0", "lambertian_factor", "purcell_F")


def run(stk):
    m = S.compute(stk, theta=THETA)["metrics"]
    return {k: m[k] for k in KEYS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = S.load_baseline()
    n0 = S.indices_of(base)
    b = run(base)
    rows = [dict(role="baseline", n=None, k=None, dn=0.0, **b)]
    print("baseline indices", n0)
    print("baseline", b)
    summary = {"baseline": b, "indices": n0, "layers": {}}
    for role, (n, k) in n0.items():
        by_dn = {}
        for dn in DN:
            r = run(S.with_indices(base, {role: (n + dn, k)}))
            by_dn[dn] = r
            rows.append(dict(role=role, n=n + dn, k=k, dn=dn, **r))
        slope_angle = (by_dn[0.01]["half_intensity_angle_deg"] - by_dn[-0.01]["half_intensity_angle_deg"]) / 0.02
        slope_eta = (by_dn[0.01]["eta_out_air"] - by_dn[-0.01]["eta_out_air"]) / 0.02
        summary["layers"][role] = {
            "n0": n,
            "d_half_angle_per_0.01": slope_angle * 0.01,          # degrees per 0.01 index
            "d_eta_out_per_0.01_abs_pct": slope_eta * 0.01 * 100,  # absolute % per 0.01 index
            "dn_for_1deg": 1.0 / abs(slope_angle) if slope_angle else None,
            "half_angle_at": {str(dn): by_dn[dn]["half_intensity_angle_deg"] for dn in DN},
            "eta_out_at": {str(dn): by_dn[dn]["eta_out_air"] for dn in DN},
        }
        print(f"{role}: n0={n}  d(theta_half)/dn = {slope_angle:+.1f} deg per unit index "
              f"({slope_angle * 0.01:+.3f} deg per 0.01);  d(eta)/dn = {slope_eta * 100:+.1f} % abs per unit")
        for dn in DN:
            r = by_dn[dn]
            print(f"    dn={dn:+.2f}  theta_half={r['half_intensity_angle_deg']:.2f}  "
                  f"eta={r['eta_out_air'] * 100:.2f}%  I60/I0={r['I60_over_I0']:.3f}")
    summary["absorption"] = {}
    for role in ("ETL", "HTL", "HIL"):
        n, _ = n0[role]
        summary["absorption"][role] = {}
        for kv in K_VALUES:
            r = run(S.with_indices(base, {role: (n, kv)}))
            rows.append(dict(role=role, n=n, k=kv, dn=0.0, **r))
            summary["absorption"][role][str(kv)] = r
            print(f"{role} k={kv}: theta_half={r['half_intensity_angle_deg']:.2f}  "
                  f"eta={r['eta_out_air'] * 100:.2f}%  F={r['purcell_F']:.3f}")
    with open(OUT / "sensitivity_numbers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["role", "n", "k", "dn", *KEYS])
        w.writeheader()
        w.writerows(rows)
    (OUT / "sensitivity_numbers.json").write_text(json.dumps(summary, indent=1))
    print("written to", OUT)


if __name__ == "__main__":
    main()
