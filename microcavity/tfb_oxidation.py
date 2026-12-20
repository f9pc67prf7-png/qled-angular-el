"""TFB oxidation: how the angular emission changes as TFB turns into TFB+.

Input: examples/TFB_oxidation/TFB_vs_TFBplus_nk.xlsx (n, k of TFB, 460-700 nm):
pristine; A = full TFB+ with the polaron peak near 650 nm; B = full TFB+ with the
peak near 775 nm; C = light oxidation. These are model values (a Lorentz
oscillator added to a Cauchy-type pristine curve), not measurements.

Amendment to "changing n": n and k cannot change independently (Kramers-Kronig).
Adding a Lorentz oscillator whose strength is proportional to the polaron density
means the dielectric function changes linearly with the oxidized fraction x:

    eps(x, lambda) = eps_pristine(lambda) + x * (eps_full(lambda) - eps_pristine(lambda))

Case C of the table is this mix with x = 0.033 of case A (to 1e-4), which
confirms the model. x runs from 0 (pristine) to 1 (the whole layer oxidized, an
upper bound: in a device mostly the interface region degrades).

Each legend entry is an emission band centred at lambda_c (Gaussian, FWHM 25 nm),
lambda_c = 585 ... 665 nm in 20 nm steps; 625 nm is the device's QD emission. The
TFB n, k are taken at every wavelength of the band (dispersion included); the other
layers keep their 630 nm values. Distances are from the pristine result at the
same lambda_c.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from openpyxl import load_workbook

from . import sensitivity as S
from . import workbook as W

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples" / "TFB_oxidation" / "TFB_vs_TFBplus_nk.xlsx"
OUT = W.FOLDER / "tfb_oxidation"
CENTRES = (585, 605, 625, 645, 665)
DEVICE_NM = 625
FWHM = 25.0
FRACTIONS = (0.0, 0.0332, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LIGHT_X = 0.0332
SCENARIOS = {"A": "full TFB⁺, polaron peak ≈ 650 nm", "B": "full TFB⁺, polaron peak ≈ 775 nm"}
LINE = {585: "#6a4ce2", 605: "#257de0", 625: "#191919", 645: "#f47230", 665: "#dc3c3d"}
METRICS = [  # key, label, plot change from pristine?
    ("eta_out_air", "η_out into air", False),
    ("purcell_F", "total dipole power F (decay-rate enhancement)", False),
    ("air_power_per_dipole", "power reaching air per dipole (η_out × F)", False),
    ("lambertian_factor", "EQE (true) / EQE (Lambertian assumption)", False),
    ("I60_over_I0", "I(60°) / I(0°)", False),
    ("half_intensity_angle_deg", "half-intensity angle (°)", False),
    ("peak_nm_0deg", "Δ peak wavelength at 0° (nm)", True),
    ("peak_nm_30deg", "Δ peak wavelength at 30° (nm)", True),
    ("peak_nm_60deg", "Δ peak wavelength at 60° (nm)", True),
    ("peak_shift_0_60_nm", "peak shift 0° → 60° (nm)", False),
    ("fwhm_nm_0deg", "Δ FWHM at 0° (nm)", True),
]
DIST_FIGS = (("fig6b", "Fig. 6b profile"), ("polar", "polar (solid-angle weighted)"),
             ("fig5e", "Fig. 5e spectra, all angles"), ("fig5f", "Fig. 5f spectra, all angles"))


# --- input ------------------------------------------------------------------------
def load_nk(path=DATA):
    rows = list(load_workbook(path, data_only=True)["nk_460-700"].iter_rows(min_row=2, values_only=True))
    a = np.array([r[:12] for r in rows if r and r[0] is not None], float)
    return {"wl": a[:, 0], "pristine": a[:, 1] + 1j * a[:, 2], "A": a[:, 3] + 1j * a[:, 4],
            "B": a[:, 6] + 1j * a[:, 7], "C": a[:, 9] + 1j * a[:, 10]}


def mixed_index(nk, scenario, x):
    """Complex index of TFB with oxidized fraction x (linear in the dielectric function)."""
    ep = nk["pristine"] ** 2
    m = np.sqrt(ep + x * (nk[scenario] ** 2 - ep))
    return np.where(m.imag < 0, -m, m)


def stack_for(base, nk, scenario, x):
    data = json.loads(json.dumps(base.data))
    data["wavelengths_nm"] = [float(v) for v in nk["wl"]]
    m = mixed_index(nk, scenario, x)
    tfb = data["layers"][base.layer_index(S.ROLES["HTL"])]
    tfb["n"] = [float(v) for v in m.real]
    tfb["k"] = [float(max(v, 0.0)) for v in m.imag]
    return S.Stack.from_mapping(data)


def band(centre, nk):
    lo, hi = nk["wl"][0], nk["wl"][-1]
    return np.arange(max(lo, centre - 40), min(hi, centre + 40) + 0.1, 2.0)


# --- calculation --------------------------------------------------------------------
def _key(path):
    h = hashlib.sha256(Path(path).read_bytes())
    h.update(json.dumps([CENTRES, FWHM, FRACTIONS, sorted(SCENARIOS), S.BASELINE.read_text()]).encode())
    h.update((ROOT / "microcavity" / "sensitivity.py").read_bytes())
    return h.hexdigest()[:16]


def run_all(path=DATA, progress=None, use_cache=True):
    """List of records, one per (scenario, x, centre). Cached on disk."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"results_{_key(path)}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text())
    nk, base = load_nk(path), S.load_baseline()
    jobs = [(s, x, c) for s in SCENARIOS for x in FRACTIONS for c in CENTRES]
    pristine, records = {}, []
    for i, (s, x, c) in enumerate(jobs):
        res = S.compute(stack_for(base, nk, s, x), peak_nm=c, fwhm_nm=FWHM, wavelengths=band(c, nk))
        if x == 0:
            pristine[c] = res
        m = mixed_index(nk, s, x)[np.argmin(np.abs(nk["wl"] - c))]
        m0 = nk["pristine"][np.argmin(np.abs(nk["wl"] - c))]
        tables = S.distance_tables(res, pristine[c])
        records.append({"scenario": s, "x": x, "centre_nm": c, "n": m.real, "k": m.imag,
                        "dn": m.real - m0.real, "metrics": res["metrics"],
                        "distances": {f: {r["metric"]: dict(zip(t["columns"], r["values"]))
                                          for r in t["rows"]} for f, t in tables.items()},
                        "units": {f: {r["metric"]: r["unit"] for r in t["rows"]} for f, t in tables.items()}})
        if progress:
            progress(i + 1, len(jobs))
    cache.write_text(json.dumps(records))
    return records


# --- figures -----------------------------------------------------------------------
def _style(ax):
    ax.grid(color="#e7e7e7", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _series(records, scenario, centre, value, xaxis):
    pts = [r for r in records if r["scenario"] == scenario and r["centre_nm"] == centre]
    pts.sort(key=lambda r: r["x"])
    xs = [r["x"] if xaxis == "x" else r["dn"] for r in pts]
    return np.array(xs), np.array([value(r) for r in pts]), pts


def _panel(ax, records, scenario, value, xaxis):
    for c in CENTRES:
        xs, ys, pts = _series(records, scenario, c, value, xaxis)
        ax.plot(xs, ys, color=LINE[c], lw=2.6 if c == DEVICE_NM else 1.6, marker="o", ms=3,
                label=f"{c} nm" + (" (device)" if c == DEVICE_NM else ""))
        if scenario == "A":
            light = [i for i, p in enumerate(pts) if abs(p["x"] - LIGHT_X) < 1e-9]
            if light:
                ax.plot(xs[light], ys[light], "D", ms=6, mfc="white", mec=LINE[c], zorder=5)
    ax.set_xlabel("oxidized fraction x" if xaxis == "x" else "Δn of TFB at the band centre")
    ax.set_title(f"{scenario}: {SCENARIOS[scenario]}", fontsize=9)
    _style(ax)



def _mix_panel(ax, records, scenario, ylabel=True, small=False):
    """Amendment panel: the oxidized fraction (TFB+ share, %) behind each Δn of the panel above."""
    _panel(ax, records, scenario, lambda r: 100 * r["x"], "dn")
    ax.set_title(f"{scenario}: TFB⁺ share needed for this Δn", fontsize=8 if small else 9)
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    if ylabel:
        ax.set_ylabel("oxidized\nfraction x (%)")


def fraction_for(records, scenario, centre, dn):
    """Oxidized fractions (%) at which TFB's n at the band centre has changed by dn.

    Several values when the curve folds back (A at 645 nm); none when dn is out of reach."""
    pts = sorted((r for r in records if r["scenario"] == scenario and r["centre_nm"] == centre),
                 key=lambda r: r["x"])
    out = []
    for a, b in zip(pts, pts[1:]):
        lo, hi = a["dn"] - dn, b["dn"] - dn
        if lo == 0:
            out.append(100 * a["x"])
        elif lo * hi < 0:
            out.append(100 * (a["x"] + (b["x"] - a["x"]) * lo / (lo - hi)))
    if pts and pts[-1]["dn"] == dn:
        out.append(100 * pts[-1]["x"])
    return out


def mixture_caption(records):
    def fmt(s, dn):
        v = fraction_for(records, s, DEVICE_NM, dn)
        return " or ".join(f"{x:.0f} %" if x >= 10 else f"{x:.1f} %" for x in v) if v else "not reached"
    full = {s: next(r["dn"] for r in records if r["scenario"] == s and r["centre_nm"] == DEVICE_NM and r["x"] == 1.0)
            for s in SCENARIOS}
    steps = (-0.01, -0.05, -0.1)
    return (" Lower panels (amendment): the oxidized fraction x, i.e. the share of TFB⁺ in the TFB/TFB⁺ mixture "
            "(in %), that produces each Δn above; read a Δn on the upper panel straight down. x = 100 % is "
            "\"full TFB⁺\": every TFB unit of the 36 nm layer oxidized, the spreadsheet's case A or B. "
            f"At the device wavelength ({DEVICE_NM} nm): "
            + "; ".join(f"Δn = {d:+.2f} needs x ≈ {fmt('A', d)} (A), {fmt('B', d)} (B)" for d in steps)
            + f"; full TFB⁺ gives Δn = {full['A']:+.3f} (A), {full['B']:+.3f} (B). "
            "Light oxidation (case C, x = 3.3 %) gives Δn ≈ −0.006 to −0.009. Where a curve folds back "
            "(A at 645 nm), one Δn belongs to two fractions.")


def _metric_value(key, relative, records):
    zero = {(r["scenario"], r["centre_nm"]): r["metrics"][key] for r in records if r["x"] == 0}
    if relative:
        return lambda r: r["metrics"][key] - zero[(r["scenario"], r["centre_nm"])]
    return lambda r: r["metrics"][key]


def figure_input(nk):
    fig = Figure(figsize=(11, 3.8))
    ax1, ax2 = fig.subplots(1, 2)
    wl = nk["wl"]
    for name, colour, label in (("pristine", "#191919", "pristine"), ("A", "#f47230", "A: full, peak ≈ 650 nm"),
                                ("B", "#257de0", "B: full, peak ≈ 775 nm"), ("C", "#00b894", "C: light (x = 0.033 of A)")):
        ax1.plot(wl, nk[name].real, color=colour, lw=2, label=label)
        ax2.plot(wl, nk[name].imag, color=colour, lw=2, label=label)
    for x in (0.25, 0.5, 0.75):
        for name, colour in (("A", "#f47230"), ("B", "#257de0")):
            m = mixed_index(nk, name, x)
            ax1.plot(wl, m.real, color=colour, lw=0.8, ls=":")
            ax2.plot(wl, m.imag, color=colour, lw=0.8, ls=":")
    for ax, lab in ((ax1, "n of TFB"), (ax2, "k of TFB")):
        for c in CENTRES:
            ax.axvspan(c - FWHM / 2, c + FWHM / 2, color=LINE[c], alpha=0.07, lw=0)
            ax.axvline(c, color=LINE[c], lw=0.8, ls="--")
        ax.set(xlabel="wavelength (nm)", ylabel=lab)
        _style(ax)
    ax2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def figures(records, nk, xaxis="dn"):
    """[(file name, title, caption, Figure)] in page order."""
    out = [("00_input_nk.png", "Input: n and k of TFB and TFB⁺",
            "Pristine TFB and the three oxidized cases of the spreadsheet (solid), and mixtures "
            "x = 0.25, 0.5, 0.75 of A and B (dotted), obtained by mixing the dielectric functions. "
            "Shaded bands: the five emission bands used below (centre ± FWHM/2). Case C coincides "
            "with x = 0.033 of A, which supports the mixing rule. In A the absorption (k up to 0.57) "
            "sits right on the red emission; in B, n drops by about 0.24 and k rises towards the NIR.",
            figure_input(nk))]
    xs_note = ("Horizontal axis: change of TFB's n at the band centre (each wavelength has its own range, "
               "and k changes together with n). In A at 645 and 665 nm, n hardly changes or reverses while k "
               "grows strongly, so those curves fold back; switch to the oxidized-fraction axis to read them."
               if xaxis == "dn" else
               "Horizontal axis: oxidized fraction x (0 = pristine, 1 = the whole layer oxidized).")
    mix_note = mixture_caption(records) if xaxis == "dn" else ""
    n = 1
    for key, label, relative in METRICS:
        if xaxis == "dn":
            fig = Figure(figsize=(11, 5.6))
            gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.7])
            axes = [fig.add_subplot(gs[0, 0])]
            axes.append(fig.add_subplot(gs[0, 1], sharey=axes[0]))
        else:
            fig = Figure(figsize=(11, 3.6))
            axes = fig.subplots(1, 2, sharey=True)
        for ax, s in zip(axes, SCENARIOS):
            _panel(ax, records, s, _metric_value(key, relative, records), xaxis)
        axes[0].set_ylabel(label)
        axes[1].legend(fontsize=8, frameon=False, title="band centre", title_fontsize=8)
        if xaxis == "dn":
            for col, s in enumerate(SCENARIOS):
                _mix_panel(fig.add_subplot(gs[1, col], sharex=axes[col]), records, s, ylabel=col == 0)
        fig.tight_layout()
        ref = {c: next(r["metrics"][key] for r in records if r["x"] == 0 and r["centre_nm"] == c) for c in CENTRES}
        caption = (f"{label}{' (change from pristine at the same wavelength)' if relative else ''}. "
                   f"Pristine values: " + ", ".join(f"{c} nm: {ref[c]:.4g}" for c in CENTRES) + ". "
                   + xs_note + " Diamonds (A): light oxidation, case C." + mix_note)
        out.append((f"{n:02d}_metric_{key}.png", f"Metric: {label}", caption, fig))
        n += 1
    labels = {k: lab for k, lab, _ in S.DISTANCES}
    for key in S.DISTANCE_KEYS:
        mix = xaxis == "dn"
        if mix:
            fig = Figure(figsize=(15, 10.8))
            gs = fig.add_gridspec(4, 4, height_ratios=[3, 1.5, 3, 1.5])
            axes = np.array([[fig.add_subplot(gs[2 * row, col]) for col in range(4)] for row in range(2)])
        else:
            fig = Figure(figsize=(15, 6.6))
            axes = fig.subplots(2, 4)
        unit = None
        for row, s in enumerate(SCENARIOS):
            for col, (f, ftitle) in enumerate(DIST_FIGS):
                ax = axes[row, col]
                _panel(ax, records, s, lambda r, f=f: r["distances"][f][key]["all"], xaxis)
                ax.set_title(f"{s}: {ftitle}", fontsize=9)
                unit = records[0]["units"][f][key]
                if col == 0:
                    ax.set_ylabel(f"{labels[key]} ({unit})")
                if mix:
                    _mix_panel(fig.add_subplot(gs[2 * row + 1, col], sharex=ax), records, s,
                               ylabel=col == 0, small=True)
        axes[0, 3].legend(fontsize=7, frameon=False, title="band centre", title_fontsize=7)
        fig.tight_layout()
        caption = (f"{labels[key]} of each figure from its pristine version at the same band centre; rows: "
                   "scenario A (top) and B (bottom); columns: Archer Fig. 6b profile, the Mischok-style polar "
                   "plot (weighted by solid angle), and the spectra of Fig. 5e and 5f taken over all their "
                   "angles. " + xs_note + " Per-angle values are in the workbook (sheet tfb_distances)." + mix_note)
        out.append((f"{n:02d}_distance_{key}.png", f"Distance: {labels[key]}", caption, fig))
        n += 1
    out.append((f"{n:02d}_representative.png", "Which wavelengths represent the device?",
                representative_caption(records), figure_representative(records)))
    return out


def _span(records, scenario, centre, value):
    xs, ys, _ = _series(records, scenario, centre, value, "x")
    return ys[-1] - ys[0]


def figure_representative(records):
    """Change at full oxidation for each band centre, and its difference from 625 nm."""
    keys = [("half_intensity_angle_deg", "Δ half-intensity angle (°)", lambda r: r["metrics"]["half_intensity_angle_deg"]),
            ("eta", "Δ η_out (percentage points)", lambda r: 100 * r["metrics"]["eta_out_air"]),
            ("I60", "Δ I(60°)/I(0°)", lambda r: r["metrics"]["I60_over_I0"]),
            ("d6b", "Euclidean distance, Fig. 6b", lambda r: r["distances"]["fig6b"]["euclidean"]["all"]),
            ("d5e", "Euclidean distance, Fig. 5e", lambda r: r["distances"]["fig5e"]["euclidean"]["all"]),
            ("sam", "spectral angle, Fig. 6b (°)", lambda r: r["distances"]["fig6b"]["spectral_angle"]["all"])]
    fig = Figure(figsize=(15, 6.4))
    axes = fig.subplots(2, 3).ravel()
    width = 0.38
    for ax, (_, label, value) in zip(axes, keys):
        for j, (s, colour) in enumerate(zip(SCENARIOS, ("#f47230", "#257de0"))):
            vals = [_span(records, s, c, value) for c in CENTRES]
            pos = np.arange(len(CENTRES)) + (j - 0.5) * width
            ax.bar(pos, vals, width, color=colour, label=f"{s}: {SCENARIOS[s]}")
            ref = vals[CENTRES.index(DEVICE_NM)]
            for p, v in zip(pos, vals):
                ax.text(p, v, f"{v:.2g}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5)
            ax.axhline(ref, color=colour, lw=0.8, ls=":")
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_xticks(range(len(CENTRES)), [f"{c}" + ("\n(device)" if c == DEVICE_NM else "") for c in CENTRES])
        ax.set_xlabel("band centre (nm)")
        ax.set_title(label + "  (x: 0 → 1)", fontsize=9)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


def representative_caption(records):
    def closeness(s):
        out = []
        for c in CENTRES:
            if c == DEVICE_NM:
                continue
            diffs = []
            for key, _, relative in [m for m in METRICS if m[0] in
                                     ("eta_out_air", "lambertian_factor", "I60_over_I0", "half_intensity_angle_deg")]:
                v = _metric_value(key, relative, records)
                _, y, _ = _series(records, s, c, v, "x")
                _, y0, _ = _series(records, s, DEVICE_NM, v, "x")
                diffs.append(np.max(np.abs((y - y[0]) - (y0 - y0[0]))) / (np.max(np.abs(y0 - y0[0])) or 1))
            out.append((float(np.mean(diffs)), c))
        return sorted(out)
    parts = []
    for s in SCENARIOS:
        ranked = closeness(s)
        parts.append(f"scenario {s}: closest to 625 nm are " + ", ".join(f"{c} nm ({100 * d:.0f} %)" for d, c in ranked))
    return ("Change of key quantities between pristine and fully oxidized TFB, for each band centre (bars; "
            "dotted line: the 625 nm device value). A wavelength represents the device well if its bar "
            "matches 625 nm. Mean relative deviation of the oxidation-induced change in η_out, Lambertian "
            "factor, I(60°)/I(0°) and half-intensity angle from the 625 nm curve — " + "; ".join(parts) + ". "
            "The changes of the angular shape (half-intensity angle, I(60°)/I(0°), distances) follow Δn: in A they "
            "are large at 585-605 nm, where n drops most, and small at 645-665 nm, where n hardly changes although "
            "k is largest; in B, where Δn is similar at all wavelengths, they shrink more gently towards the red. "
            "The loss of η_out is set mainly by absorption and near-field quenching and is similar at all five "
            "wavelengths. No single neighbouring wavelength reproduces the 625 nm result closely in A, so compute "
            "with the device's own emission band rather than a substitute wavelength.")


# --- outputs ------------------------------------------------------------------------
def save_outputs(records, nk):
    OUT.mkdir(parents=True, exist_ok=True)
    for xaxis in ("dn", "x"):
        folder = OUT / f"figures_vs_{'delta_n' if xaxis == 'dn' else 'fraction'}"
        folder.mkdir(exist_ok=True)
        for name, title, caption, fig in figures(records, nk, xaxis):
            fig.savefig(folder / name, dpi=130, bbox_inches="tight")
    W.replace_sheet("tfb_nk_input", ["wavelength_nm", "n_pristine", "k_pristine", "n_A", "k_A", "n_B", "k_B",
                                     "n_C", "k_C", "n_mix_0.033A", "k_mix_0.033A"],
                    [[float(w), *(float(v) for c in ("pristine", "A", "B", "C") for v in (nk[c][i].real, nk[c][i].imag)),
                      float(mixed_index(nk, "A", LIGHT_X)[i].real), float(mixed_index(nk, "A", LIGHT_X)[i].imag)]
                     for i, w in enumerate(nk["wl"])])
    W.replace_sheet("tfb_metrics", ["scenario", "oxidized_fraction", "band_centre_nm", "n_TFB_at_centre",
                                    "k_TFB_at_centre", "dn_TFB_at_centre", "metric", "value"],
                    [[r["scenario"], r["x"], r["centre_nm"], r["n"], r["k"], r["dn"], m, v]
                     for r in records for m, v in r["metrics"].items()])
    W.replace_sheet("tfb_distances", ["scenario", "oxidized_fraction", "band_centre_nm", "dn_TFB_at_centre",
                                      "figure", "distance", "unit", "column", "value"],
                    [[r["scenario"], r["x"], r["centre_nm"], r["dn"], f, k, r["units"][f][k], col, v]
                     for r in records for f, d in r["distances"].items() for k, vals in d.items()
                     for col, v in vals.items()])
    return OUT
