"""Option 3: sensitivity of the angular emission to the refractive indices.

Builds on option 2 (device.evaluate, Stack): the calibrated thesis Fig. 1.14
stack is taken as baseline, the n and k of four layers are changed, and the
quantities of Archer et al. (2021) Fig. 6b (intensity against angle, also drawn
as the polar plot of Mischok et al. (2023) Fig. 3e,f) and Fig. 5e/5f (spectra at
fixed angles) are computed.

Figures are made with matplotlib's object API (no pyplot), so they can be drawn
from several server threads.
"""
import copy
import io
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from . import device as D
from .stackfile import Stack, StackError, read_stack_file

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "examples" / "thesis_fig1_14" / "calibrated.yaml"
STACK_IMAGE = ROOT / "output" / "thesis_fig1_14" / "figures" / "g1_stack.png"

# role -> layer name in the baseline stack
ROLES = {"ETL": "ZnMgO", "EML": "QD", "HTL": "TFB", "HIL": "PEDOT:PSS"}
ROLE_NAMES = {"ETL": "ETL (ZnO / ZnMgO)", "EML": "EML (QD)", "HTL": "HTL (TFB)",
              "HIL": "HIL (PEDOT:PSS)"}
ANGLES_5E = (0, 20, 40, 60, 80)          # Archer Fig. 5e (bottom-emitting device)
ANGLES_5F = (0, 15, 30, 45, 60)          # Archer Fig. 5f
THETA = np.arange(0.0, 90.0, 1.0)
WAVELENGTHS = np.arange(560.0, 700.1, 2.0)
EMITTER = {"peak_nm": 625.0, "fwhm_nm": 25.0}   # thesis red-QD PL peak; width assumed

COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#dc3c3d"]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


# --- inputs --------------------------------------------------------------------
def load_baseline(path=None):
    return Stack.from_mapping(read_stack_file(path or BASELINE))


def indices_of(stk, wavelength=None):
    """{role: (n, k)}; for wavelength-dependent layers, the value at `wavelength`
    (default: the stack's wavelength_nm)."""
    wl = stk.data["wavelength_nm"] if wavelength is None else wavelength
    out = {}
    for role, name in ROLES.items():
        m = stk.index(stk.layers[stk.layer_index(name)], wl)
        out[role] = (float(m.real), float(m.imag))
    return out


def with_indices(stk, changes):
    """Copy of the stack with {role: (n, k)} or {role: n} applied."""
    data = copy.deepcopy(stk.data)
    for role, value in changes.items():
        if role not in ROLES:
            raise StackError(f"unknown layer role {role!r}; use one of {list(ROLES)}")
        n, k = value if isinstance(value, (tuple, list)) else (value, None)
        layer = data["layers"][stk.layer_index(ROLES[role])]
        layer["n"] = float(n)
        if k is not None:
            layer["k"] = float(k)
        if not 1.0 <= layer["n"] <= 3.5 or not 0 <= layer["k"] <= 1:
            raise StackError(f"{role}: n must be 1-3.5 and k 0-1 (got {layer['n']}, {layer['k']})")
    return Stack.from_mapping(data)


def emitter_spectrum(wavelengths, peak_nm=None, fwhm_nm=None):
    peak = EMITTER["peak_nm"] if peak_nm is None else peak_nm
    fwhm = EMITTER["fwhm_nm"] if fwhm_nm is None else fwhm_nm
    s = np.exp(-4 * np.log(2) * ((wavelengths - peak) / fwhm) ** 2)
    return s / s.sum()


# --- calculation ---------------------------------------------------------------------
def compute(stk, f_h=2 / 3, wavelengths=WAVELENGTHS, theta=THETA, peak_nm=None, fwhm_nm=None):
    """Angular intensity in air and spectra at fixed angles, per generated photon.

    For each wavelength, option 2's device.evaluate gives the physical intensity
    in air per steradian (glass-air interface with recycling) and eta_out; these
    are weighted with the emitter spectrum.
    """
    weights = emitter_spectrum(wavelengths, peak_nm, fwhm_nm)
    res = D.evaluate(stk, spectrum=[(float(w), 1.0) for w in wavelengths], detail=False,
                     theta=np.radians(theta))
    per_wl = [D.combine([r], f_h) for r in res]
    I = np.array([c["angular"] for c in per_wl]) * weights[:, None]     # (wl, theta)
    eta = float(sum(w * c["eta_out"] for w, c in zip(weights, per_wl)))
    angular = I.sum(axis=0)
    norm = angular / angular[0]
    forward_peak = I[:, 0].max()
    angles = sorted(set(ANGLES_5E) | set(ANGLES_5F))
    spectra = {a: I[:, int(np.argmin(np.abs(theta - a)))] / forward_peak for a in angles}

    def peak(a):
        """Peak wavelength with parabolic interpolation (sub-grid shifts)."""
        y = spectra[a]
        if len(y) < 3:
            return float(wavelengths[np.argmax(y)])
        i = int(np.clip(np.argmax(y), 1, len(y) - 2))
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        frac = 0.5 * (y[i - 1] - y[i + 1]) / den if den else 0.0
        return float(wavelengths[i] + frac * (wavelengths[1] - wavelengths[0]))

    def fwhm(y):
        half, i = y.max() / 2, int(np.argmax(y))
        left = np.nonzero(y[:i] < half)[0]
        right = np.nonzero(y[i:] < half)[0]
        if not len(left) or not len(right):
            return float("nan")
        a, b = left[-1], i + right[0]
        lo = np.interp(half, [y[a], y[a + 1]], [wavelengths[a], wavelengths[a + 1]])
        hi = np.interp(half, [y[b], y[b - 1]], [wavelengths[b], wavelengths[b - 1]])
        return float(hi - lo)

    below_half = np.nonzero(norm < 0.5)[0]
    half_angle = float(np.interp(0.5, [norm[below_half[0]], norm[below_half[0] - 1]],
                                 [theta[below_half[0]], theta[below_half[0] - 1]])) if len(below_half) else 90.0
    F = float(sum(w * c["F"] for w, c in zip(weights, per_wl)))
    metrics = {
        "eta_out_air": eta,
        "lambertian_factor": float(eta / (np.pi * angular[0])),
        "I60_over_I0": float(np.interp(60, theta, norm)),
        "half_intensity_angle_deg": half_angle,
        "peak_nm_0deg": peak(0), "peak_nm_30deg": peak(30), "peak_nm_60deg": peak(60),
        "peak_shift_0_60_nm": peak(60) - peak(0),
        "fwhm_nm_0deg": fwhm(spectra[0]),
        # not in the workbook's runs sheet: total power F (Purcell factor) and the power
        # reaching air per dipole (eta_out x F), which separate quenching from out-coupling
        "purcell_F": F,
        "air_power_per_dipole": float(sum(w * c["eta_out"] * c["F"] for w, c in zip(weights, per_wl))),
    }
    centre = EMITTER["peak_nm"] if peak_nm is None else peak_nm
    return {"indices": indices_of(stk, float(np.clip(centre, wavelengths[0], wavelengths[-1])))
            if stk.has_dispersion else indices_of(stk), "f_h": float(f_h), "theta": theta, "angular": angular,
            "angular_norm": norm, "lambertian": np.cos(np.radians(theta)),
            "wavelengths": wavelengths, "spectra": spectra, "metrics": metrics,
            "emitter": {"peak_nm": peak_nm or EMITTER["peak_nm"], "fwhm_nm": fwhm_nm or EMITTER["fwhm_nm"]}}


def oat_values(baseline_n, deltas=(-0.2, -0.1, 0.0, 0.1, 0.2)):
    return [round(baseline_n + d, 4) for d in deltas]


# --- figures -----------------------------------------------------------------------
def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED)


def _mirror(theta, values):
    return np.concatenate([-theta[::-1], theta]), np.concatenate([values[::-1], values])


def fig_6b(states, title="Intensity vs. angle (Archer Fig. 6b)", size=(6.4, 4.2)):
    """states: [(label, result, style)] with style 'base' (grey dashed) or a colour."""
    fig = Figure(figsize=size)
    ax = fig.add_subplot()
    theta = states[0][1]["theta"]
    x, lam = _mirror(theta, np.cos(np.radians(theta)))
    ax.plot(x, lam, color=INK, ls=":", lw=1.2, label="Lambertian")
    for label, r, style in states:
        x, y = _mirror(r["theta"], r["angular_norm"])
        if style == "base":
            ax.plot(x, y, color=MUTED, ls="--", lw=1.6, label=label)
        else:
            ax.plot(x, y, color=style, lw=2, label=label)
    ax.set(xlim=(-90, 90), ylim=(0, 1.08), xticks=range(-90, 91, 30), xlabel="Angle (degrees)",
           ylabel="Normalized intensity (a.u.)")
    ax.set_title(title, fontsize=10)
    _style(ax)
    ax.legend(fontsize=7, loc="lower center", frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def fig_polar(states, title="Angle-resolved intensity (Mischok Fig. 3e,f style)", size=(5.2, 4.2)):
    fig = Figure(figsize=size)
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    theta = states[0][1]["theta"]
    x, lam = _mirror(theta, np.cos(np.radians(theta)))
    ax.plot(np.radians(x), lam, color=INK, ls=":", lw=1.2, label="Lambertian")
    for label, r, style in states:
        x, y = _mirror(r["theta"], r["angular_norm"])
        if style == "base":
            ax.plot(np.radians(x), y, color=MUTED, ls="--", lw=1.6, label=label)
        else:
            ax.plot(np.radians(x), y, color=style, lw=2, label=label)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.set_xticks(np.radians(range(-90, 91, 30)))
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.08), frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def fig_spectra(result, angles, title, base=None, size=(6.4, 4.2)):
    """Spectra at fixed angles, normalized to the forward peak (Archer Fig. 5e/5f)."""
    fig = Figure(figsize=size)
    ax = fig.add_subplot()
    wl = result["wavelengths"]
    for a, colour in zip(angles, COLOURS):
        ax.plot(wl, result["spectra"][a], color=colour, lw=2, label=f"{a}°")
        if base is not None:
            ax.plot(wl, base["spectra"][a], color=colour, lw=1, ls="--", alpha=0.7)
    ax.set(xlabel="Wavelength (nm)", ylabel="Norm. spectra", xlim=(wl[0], wl[-1]), ylim=(0, 1.1))
    ax.set_title(title + ("  (dashed: baseline)" if base is not None else ""), fontsize=10)
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_spectra_grid(states, angles, title):
    """One panel per angle; one line per state (for the OAT batch)."""
    fig = Figure(figsize=(3.0 * len(angles), 3.2))
    axes = fig.subplots(1, len(angles), sharey=True)
    for ax, a in zip(axes, angles):
        for label, r, colour in states:
            ax.plot(r["wavelengths"], r["spectra"][a], color=colour, lw=1.6, label=label)
        ax.set_title(f"{a}°", fontsize=10)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylim(0, 1.1)
        _style(ax)
    axes[0].set_ylabel("Norm. spectra (to forward peak)")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def fig_summary(rows):
    """rows: [(role, n, metrics)] -> metrics against n for each role."""
    keys = [("eta_out_air", "η_out into air"), ("lambertian_factor", "EQE true / EQE Lambertian"),
            ("half_intensity_angle_deg", "half-intensity angle (°)"),
            ("peak_shift_0_60_nm", "peak shift 0°→60° (nm)")]
    fig = Figure(figsize=(12, 7))
    axes = fig.subplots(2, 2).ravel()
    for ax, (key, label) in zip(axes, keys):
        for role, colour in zip(ROLES, COLOURS):
            pts = sorted((n, m[key]) for r, n, m in rows if r == role)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colour, lw=2, ms=5,
                    label=ROLE_NAMES[role])
        ax.set(xlabel="refractive index n of the varied layer", ylabel=label)
        _style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Sensitivity of the angular-emission metrics to each layer's n "
                 "(one layer changed at a time)", fontsize=11)
    fig.tight_layout()
    return fig


def png_bytes(fig, dpi=110):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


# --- distances between a curve and the baseline -------------------------------------------
# (key, label, unit kind). unit kind: "y" = units of the plotted quantity, "x" = units of
# the curve's axis (degrees or nm), "deg" = angle between curves, "" = dimensionless.
DISTANCES = (
    ("euclidean", "Euclidean (L2)", "y"),
    ("rmse", "RMSE", "y"),
    ("manhattan", "Manhattan (L1)", "y"),
    ("chebyshev", "Chebyshev (max |Δ|)", "y"),
    ("relative_l2", "Relative L2 (%)", "%"),
    ("cosine", "Cosine distance", ""),
    ("spectral_angle", "Spectral angle", "deg"),
    ("pearson", "Correlation distance (1 − r)", ""),
    ("jensen_shannon", "Jensen–Shannon divergence (bits)", ""),
    ("wasserstein", "Wasserstein-1 (shape shift)", "x"),
)
DISTANCE_KEYS = tuple(k for k, _, _ in DISTANCES)


def distance(a, b, metric, x=None, w=None):
    """Distance of curve a from baseline b, both sampled at x with weights w.

    w are quadrature weights (default 1 per sample), rescaled to mean 1 so that
    unweighted and weighted values are on the same scale. For the distribution-type
    metrics (Jensen-Shannon, Wasserstein) each curve is normalized to unit area first.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.arange(len(a), dtype=float) if x is None else np.asarray(x, float)
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    w = w / w.mean()
    d = a - b
    if metric == "euclidean":
        return float(np.sqrt(np.sum(w * d ** 2)))
    if metric == "rmse":
        return float(np.sqrt(np.sum(w * d ** 2) / w.sum()))
    if metric == "manhattan":
        return float(np.sum(w * np.abs(d)))
    if metric == "chebyshev":
        return float(np.max(np.abs(d)))
    if metric == "relative_l2":
        return float(100 * np.sqrt(np.sum(w * d ** 2) / np.sum(w * b ** 2)))
    dot, na, nb = np.sum(w * a * b), np.sqrt(np.sum(w * a * a)), np.sqrt(np.sum(w * b * b))
    if metric == "cosine":
        return float(max(0.0, 1 - dot / (na * nb)))
    if metric == "spectral_angle":           # 2 atan(|u - v| / |u + v|): exact 0 for equal shapes
        u, v = np.sqrt(w) * a / na, np.sqrt(w) * b / nb
        return float(np.degrees(2 * np.arctan2(np.linalg.norm(u - v), np.linalg.norm(u + v))))
    if metric == "pearson":
        ma, mb = np.sum(w * a) / w.sum(), np.sum(w * b) / w.sum()
        cov = np.sum(w * (a - ma) * (b - mb))
        return float(1 - cov / np.sqrt(np.sum(w * (a - ma) ** 2) * np.sum(w * (b - mb) ** 2)))
    pa, pb = np.clip(w * a, 0, None), np.clip(w * b, 0, None)
    pa, pb = pa / pa.sum(), pb / pb.sum()
    if metric == "jensen_shannon":
        m = (pa + pb) / 2
        kl = lambda p: np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1) / np.where(m > 0, m, 1)), 0))
        return float(max(0.0, (kl(pa) + kl(pb)) / 2))
    if metric == "wasserstein":
        step = np.gradient(x)
        return float(np.sum(np.abs(np.cumsum(pa) - np.cumsum(pb)) * step))
    raise ValueError(f"unknown distance {metric!r}; choose from {DISTANCE_KEYS}")


def distance_tables(cur, base, metrics=DISTANCE_KEYS):
    """{figure: {"columns": [...], "unit_x": ..., "rows": [{"metric", "label", "unit", "values"}]}}.

    fig6b: normalized intensity vs. angle, 1 degree samples, as plotted.
    polar: the same profile, weighted by solid angle (sin θ): the natural measure
           for emission into a hemisphere.
    fig5e, fig5f: spectra (normalized to the forward peak) at each angle, and all
           angles of the figure together.
    """
    theta = cur["theta"]
    specs = {
        "fig6b": ([("all", cur["angular_norm"], base["angular_norm"], theta, None)], "°", "a.u."),
        "polar": ([("all", cur["angular_norm"], base["angular_norm"], theta,
                    np.sin(np.radians(np.maximum(theta, 0.5))))], "°", "a.u."),
    }
    for name, angles in (("fig5e", ANGLES_5E), ("fig5f", ANGLES_5F)):
        wl = cur["wavelengths"]
        cols = [(f"{a}°", cur["spectra"][a], base["spectra"][a], wl, None) for a in angles]
        cols.append(("all", np.concatenate([cur["spectra"][a] for a in angles]),
                     np.concatenate([base["spectra"][a] for a in angles]),
                     np.concatenate([wl + 1000 * i for i in range(len(angles))]), None))
        specs[name] = (cols, "nm", "a.u.")
    labels = {k: (lab, kind) for k, lab, kind in DISTANCES}
    out = {}
    for fig, (cols, xunit, yunit) in specs.items():
        rows = []
        for m in metrics:
            lab, kind = labels[m]
            unit = {"y": yunit, "x": xunit, "deg": "°", "%": "%", "": "–"}[kind]
            vals = []
            for col, a, b, x, w in cols:
                if m == "wasserstein" and col == "all" and len(cols) > 1:
                    vals.append(float(np.mean([distance(c[1], c[2], m, c[3]) for c in cols[:-1]])))
                else:
                    vals.append(distance(a, b, m, x, w))
            rows.append({"metric": m, "label": lab, "unit": unit, "values": vals})
        notes = {"polar": "weighted by solid angle (sin θ)",
                 "fig6b": "normalized intensity, 1° samples, as plotted"}.get(fig, "spectra normalized to the forward peak; "
                                                                             "all = the whole figure (Wasserstein: mean over angles)")
        out[fig] = {"columns": [c[0] for c in cols], "rows": rows, "note": notes}
    return out
