#!/usr/bin/env python3
"""Model counterparts of figures in Archer et al., Adv. Optical Mater. 9, 2000838 (2021),
for the calibrated thesis Fig. 1.14 stack. Writes to output/Archer-AdvOptMat-2021/.

    python examples/Archer-AdvOptMat-2021/make_figures.py

Assumptions (labelled on the figures too):
- emitter spectrum: Gaussian, peak 625 nm (thesis red-QD PL peak), FWHM 25 nm;
- n and k constant over wavelength (as in the thesis, "fixed at 630 nm");
- intensities in air are physical (glass-air interface with recycling), per
  photon generated (divided by F), f_h = 2/3 unless stated.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from microcavity import device as D                                # noqa: E402
from microcavity.device_plots import BLUES, GRID, INK, MUTED, STYLE  # noqa: E402
from microcavity.stackfile import Stack, read_stack_file           # noqa: E402

OUT = ROOT / "output" / "Archer-AdvOptMat-2021"
STACK = ROOT / "examples" / "thesis_fig1_14" / "calibrated.yaml"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                               "#ee7fac", "#6a4ce2")
PEAK, FWHM = 625.0, 25.0
THETA = np.linspace(0, 89.5, 180)
NOTE = "calibrated thesis Fig. 1.14 stack, 630 nm constants"


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(header)
        w.writerows(rows)


def pattern(stk, f_h):
    """Intensity in air per sr per generated photon, and eta_out (physical)."""
    c = D.combine(D.evaluate(stk, detail=False, theta=np.radians(THETA)), f_h)
    return c["angular"], c["eta_out"]


def mirror(values):
    return np.concatenate([-THETA[::-1], THETA]), np.concatenate([values[::-1], values])


# --- Fig. 1 (lower half) and Fig. 6b: angular emission --------------------------
def fig_angular(stk):
    rows = {}
    for f_h in (0.0, 2 / 3, 1.0):
        rows[f_h] = pattern(stk, f_h)
    cos = np.cos(np.radians(THETA))
    write_csv("fig6b_angular_air.csv", ["theta_deg", "I_fh0", "I_fh2_3", "I_fh1", "lambertian_norm"],
              zip(THETA, rows[0.0][0], rows[2 / 3][0], rows[1.0][0], cos))
    with plt.rc_context(STYLE):
        fig, a = plt.subplots(figsize=(7.5, 4.8))
        for f_h, colour, name, style in ((2 / 3, BLUE, "isotropic (f_h = 2/3)", "-"),
                                         (1.0, ORANGE, "horizontal (f_h = 1); same shape, as\n"
                                          "vertical dipoles send almost nothing to air", ":")):
            I = rows[f_h][0]
            x, y = mirror(I / I[0])
            a.plot(x, y, color=colour, ls=style, lw=2.5 if style == "-" else 2, label=name)
        x, y = mirror(cos)
        a.plot(x, y, color=INK, ls="--", lw=1.4, label="Lambertian")
        a.set(xlim=(-90, 90), ylim=(0, 1.05), xticks=range(-80, 81, 20), xlabel="Angle (degrees)",
              ylabel="Normalized intensity (a.u.)",
              title=f"Fig. 6b counterpart: angular emission in air ({NOTE})")
        a.title.set_fontsize(9)
        a.grid(color=GRID, lw=0.5)
        a.legend(loc="lower center", fontsize=9)
        save(fig, "fig6b_angular_emission.png")

    # Fig. 1 lower half: polar diagram
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7, 4.2))
        a = fig.add_subplot(projection="polar")
        a.set_thetamin(-90)
        a.set_thetamax(90)
        a.set_theta_zero_location("S")
        for f_h, colour, name in ((0.0, INK, "vertical (f_h = 0)"), (2 / 3, BLUE, "isotropic (f_h = 2/3)"),
                                  (1.0, ORANGE, "horizontal (f_h = 1)")):
            x, y = mirror(rows[f_h][0])
            a.plot(np.radians(x), y, color=colour, label=f"{name}: η_out {100 * rows[f_h][1]:.1f} %")
        iso_eta = rows[2 / 3][1]
        x, y = mirror(iso_eta * cos / np.pi)
        a.plot(np.radians(x), y, color=MUTED, ls="--", label="Lambertian, same power as isotropic")
        a.set_rlabel_position(-85)
        a.set_yticks([0.05, 0.10, 0.15])
        a.tick_params(axis="y", labelsize=7)
        a.set_title("Fig. 1 counterpart: emission into air (per generated photon, 1/sr)", fontsize=9)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, ncol=2)
        save(fig, "fig1_polar_emission.png")
    return rows


# --- Fig. 6d: Lambertian correction factor ---------------------------------------
def fig_correction(stk, rows):
    f_h = 2 / 3
    eta, I0 = rows[f_h][1], rows[f_h][0][0]
    factor = eta / (np.pi * I0)
    etl = np.arange(10, 151, 5.0)
    htl = np.arange(10, 151, 5.0)
    corr, etas = np.empty((len(htl), len(etl))), np.empty((len(htl), len(etl)))
    for j, h in enumerate(htl):
        for i, e in enumerate(etl):
            c = D.combine(D.evaluate(stk.with_thickness({"ZnMgO": e, "TFB": h}), detail=False,
                                     theta=np.array([0.0])), f_h)
            corr[j, i] = c["eta_out"] / (np.pi * c["angular"][0])
            etas[j, i] = c["eta_out"]
    write_csv("fig6d_correction_map.csv", ["ZnMgO_nm", "TFB_nm", "eta_out_physical", "EQE_true_over_EQE_lambertian"],
              ([e, h, etas[j, i], corr[j, i]] for j, h in enumerate(htl) for i, e in enumerate(etl)))
    with plt.rc_context(STYLE):
        fig, a = plt.subplots(figsize=(7.2, 5.4))
        from matplotlib.colors import TwoSlopeNorm
        levels = np.concatenate([np.linspace(corr.min(), 1, 9)[:-1], np.linspace(1, corr.max(), 9)])
        im = a.contourf(etl, htl, corr, levels=levels, cmap="RdBu_r",
                        norm=TwoSlopeNorm(vmin=corr.min(), vcenter=1.0, vmax=corr.max()))
        cs = a.contour(etl, htl, corr, levels=[1.0], colors=INK, linewidths=1.4)
        a.clabel(cs, fmt="Lambertian (1.00)", fontsize=8)
        a.contour(etl, htl, etas, levels=[0.30, 0.33], colors=MUTED, linewidths=0.8, linestyles=":")
        fig.colorbar(im, ax=a, label="EQE (true) / EQE (Lambertian assumption)", format="%.2f")
        a.plot(84, 36, "o", color="white", mec=INK, ms=8, label=f"calibrated stack: factor {factor:.3f}")
        a.set(xlabel="ETL (ZnMgO) thickness (nm)", ylabel="HTL (TFB) thickness (nm)",
              title="Fig. 6d counterpart: correction to a Lambertian EQE estimate\n"
                    "(< 1: sub-Lambertian, EQE overestimated; dotted: η_out = 30 %, 33 %)")
        a.title.set_fontsize(9)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
        save(fig, "fig6d_lambertian_correction.png")
    return factor, eta


# --- Fig. 5 and Fig. 6a: spectra against angle -------------------------------------
def fig_spectral(stk):
    wl = np.arange(560, 700.1, 2.0)
    pl = np.exp(-4 * np.log(2) * ((wl - PEAK) / FWHM) ** 2)
    res = D.evaluate(stk, spectrum=[(float(w), 1.0) for w in wl], detail=False, theta=np.radians(THETA))
    I = np.array([D.combine([r], 2 / 3)["angular"] for r in res]) * pl[:, None]   # (wl, theta)
    I = I / I.max()
    write_csv("fig5_spectral_angular.csv", ["wavelength_nm", *[f"{t:.1f}deg" for t in THETA]],
              ([w, *row] for w, row in zip(wl, I)))
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.6))
        x, _ = mirror(THETA)
        full = np.concatenate([I[:, ::-1], I], axis=1)
        im = a.contourf(x, wl, full, levels=np.linspace(0, 1, 11), cmap="jet")
        a.contour(x, wl, full, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.3)
        fig.colorbar(im, ax=a)
        a.set(xlabel="Angle (degrees)", ylabel="Wavelength (nm)", xticks=range(-90, 91, 30),
              title="Fig. 5b/c counterpart: intensity vs. angle and wavelength")
        for t, colour in zip((0, 20, 40, 60, 80), ("#dc3c3d", ORANGE, AQUA, BLUE, VIOLET)):
            k = int(np.argmin(np.abs(THETA - t)))
            b.plot(wl, I[:, k] / I[:, 0].max(), color=colour, label=f"{t}°")
        b.set(xlabel="Wavelength (nm)", ylabel="Norm. spectra", ylim=(0, 1.08), xlim=(wl[0], wl[-1]),
              title="Fig. 5e/f counterpart: spectra at fixed angles")
        b.legend()
        b.grid(color=GRID, lw=0.5)
        for ax in (a, b):
            ax.title.set_fontsize(10)
        fig.text(0.01, -0.03, f"Assumed emitter spectrum: Gaussian, peak {PEAK:g} nm, FWHM {FWHM:g} nm; "
                 f"n, k constant ({NOTE}); f_h = 2/3.", fontsize=8, color=MUTED)
        save(fig, "fig5_spectral_angular.png")

    forward = I[:, 0] / I[:, 0].max()
    peak_shift = [wl[np.argmax(I[:, int(np.argmin(np.abs(THETA - t)))])] for t in (0, 30, 60)]
    with plt.rc_context(STYLE):
        fig, a = plt.subplots(figsize=(7, 4.4))
        a.plot(wl, pl, color=MUTED, ls="--", label="assumed intrinsic emitter spectrum")
        a.plot(wl, forward, color="#dc3c3d", marker="o", ms=3, markevery=3, label="model: forward (0°) emission")
        a.set(xlabel="Wavelength (nm)", ylabel="Normalized intensity (a.u.)", ylim=(0, 1.05),
              title="Fig. 6a counterpart: forward spectrum (cavity filtering of the emitter spectrum)")
        a.title.set_fontsize(9)
        a.legend(fontsize=9)
        a.grid(color=GRID, lw=0.5)
        save(fig, "fig6a_forward_spectrum.png")
    return peak_shift


# --- Fig. 7 (method): angle-resolved p-polarized PL of a film on glass -----------
def fig_adpl():
    film = Stack.from_mapping({
        "wavelength_nm": 625, "outer_top": {"name": "air", "n": 1.0, "k": 0},
        "layers": [{"name": "QD", "d_nm": 30, "n": 1.8, "k": 0, "emitter": True}],
        "substrate": {"name": "glass", "n": 1.5, "k": 0},
        "outer_bottom": {"name": "air", "n": 1.0, "k": 0},
        "emitter_position": 0.5, "f_h": 2 / 3})
    from microcavity.stackfile import build_params
    p, d_e, n_air = build_params(film, 625, D.Numerics())
    dev = D.Device(p, d_e, [0.5], n_air)
    F = dev.total_power()[:, 0]
    k_g = 1.5 * dev.cav.k0
    theta = np.linspace(0, 89.5, 360)
    kappa = k_g * np.sin(np.radians(theta))
    dens = dev.transmitted(kappa, dev.cav.coefficients(kappa), "+")[:, 0, :]   # channels
    per_sr = k_g ** 2 * np.cos(np.radians(theta)) / np.pi * dens
    out = {}
    for f_h in (0.0, 2 / 3, 0.82, 1.0):
        w = D.channel_weights(f_h)
        out[f_h] = (w[0] * per_sr[0] + w[1] * per_sr[1]) / (w @ F)   # TM (p) only
    write_csv("fig7_adpl_p_polarized.csv", ["theta_glass_deg", *[f"p_fh{f:.2f}" for f in out]],
              zip(theta, *out.values()))
    with plt.rc_context(STYLE):
        fig, a = plt.subplots(figsize=(7.5, 4.6))
        for (f_h, I), colour in zip(out.items(), (INK, BLUE, AQUA, ORANGE)):
            a.plot(theta, I / out[2 / 3].max(), color=colour, label=f"f_h = {f_h:.2f}")
        a.axvline(np.degrees(np.arcsin(1 / 1.5)), color=MUTED, ls=":", lw=1)
        a.text(np.degrees(np.arcsin(1 / 1.5)) + 1, 0.05, "air light line (41.8°)", fontsize=8, color=MUTED)
        a.set(xlim=(0, 90), xlabel="Emission angle in the glass / half-cylinder (degrees)",
              ylabel="p-polarized intensity (rel. to max at f_h = 2/3)",
              title="Fig. 7 method counterpart: p-polarized angle-resolved PL,\n"
                    "30 nm QD film (n 1.8) on glass, 625 nm")
        a.title.set_fontsize(9)
        a.legend(fontsize=9)
        a.grid(color=GRID, lw=0.5)
        save(fig, "fig7_adpl_dipole_orientation.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stk = Stack.from_mapping(read_stack_file(STACK))
    rows = fig_angular(stk)
    factor, eta = fig_correction(stk, rows)
    shift = fig_spectral(stk)
    fig_adpl()
    print(f"calibrated stack: physical eta_out {100 * eta:.2f} %, EQE correction factor {factor:.3f}; "
          f"spectral peak at 0/30/60 deg: {shift}")


if __name__ == "__main__":
    main()
