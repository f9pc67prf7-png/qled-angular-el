# Sensitivity analysis (option 3)

How Archer et al. Fig. 6b (intensity vs. angle), Fig. 5e/5f (spectra at fixed angles)
and the Mischok et al. Fig. 3e,f polar plot change when the refractive indices of
ETL (ZnO / ZnMgO), EML (QD), HTL (TFB) and HIL (PEDOT:PSS) change. Thicknesses are
fixed at the calibrated thesis Fig. 1.14 stack (Al / ZnMgO 84 / QD 15 / TFB 36 /
PEDOT:PSS 35 / ITO 100 nm / glass).

    python main.py --mode sensitivity              # batch: figures in batch/, data in the workbook
    python main.py --mode sensitivity --serve      # web apps: http://127.0.0.1:8000, :8001 and :8002
    python main.py --mode sensitivity --tfb        # TFB oxidation figures and sheets only

## Contents

| Path | Content |
|---|---|
| `sensitivity_analysis.xlsx` | **everything**, in tidy tables: `runs`, `angular`, `spectra`, `distances`, `sensitivity`, `app_log`, `prompt_log`, one `PRM-*` sheet per prompt run; naming explained in its README sheet |
| `batch/<ROLE>_fig6b_angular.png`, `_fig6b_polar.png`, `_fig5e_spectra.png`, `_fig5f_spectra.png` | one layer's n changed by -0.2 ... +0.2, the others at baseline |
| `batch/summary_metrics_vs_n.png` | η_out, Lambertian correction, half-intensity angle and spectral shift against n, all four layers |
| `app_snapshots/APP-<date-time>/` | figures saved with **Save snapshot** in the interactive app |
| `tfb_oxidation/figures_vs_delta_n/`, `figures_vs_fraction/` | the port 8002 plots (TFB oxidation), against Δn or the oxidized fraction |
| `prompt_runs/PRM-<date-time>-<slug>/` | figures from scripts made in the prompt app (the scripts themselves are in `prompt_scripts/` at the repository root) |

## First results (batch, n changed by ±0.2)

| Layer | η_out into air | I(60°)/I(0°) (Lambertian 0.5) | peak shift 0° → 60° |
|---|---|---|---|
| ETL 1.4 → 1.8 | 38.7 → 27.3 % | 0.38 → 0.58 | -0.35 → -0.70 nm |
| EML 1.6 → 2.0 | 30.0 → 35.3 % | 0.42 → 0.49 | -0.48 → -0.60 nm |
| HTL 1.5 → 1.9 | 36.5 → 29.7 % | 0.39 → 0.52 | -0.46 → -0.55 nm |
| HIL 1.3 → 1.7 | 35.9 → 31.0 % | 0.44 → 0.46 | -0.64 → -0.45 nm |

The **angular distribution is sensitive to the ETL and HTL indices**, much less to
PEDOT:PSS. The **spectra hardly change** (peak shifts below 1 nm): this bottom-emitting
device is a weak cavity, unlike the top-emitting microcavity of Archer's Fig. 5f.

## Assumptions

- Emitter spectrum: Gaussian, peak 625 nm (thesis red-QD PL peak), FWHM 25 nm
  (changeable: `--peak`, `--fwhm`, or in the app).
- n and k constant over wavelength (as in the thesis, "fixed at 630 nm").
- f_h = 2/3 unless changed; intensities in air include the glass-air interface
  (physical, with recycling) and are per generated photon.

## The two apps

**Port 8000, interactive.** Sliders for n (all four layers) and k (ETL, HTL, HIL; the
emitter must stay loss-free), f_h and the emitter spectrum. The four figures update
in about 1 s against the baseline (dashed). Every state is logged (sheet `app_log`);
**Save snapshot** stores the full curves (sheets `runs`, `angular`, `spectra`), all
distances (sheet `distances`) and the figures.

**Distance from baseline** (left panel; tick one or more, Euclidean by default). A
table under each plot gives the distance of the current curve from the baseline
curve. For Fig. 5e/5f there is one column per angle plus "all" (the whole figure).

| Distance | Meaning | Unit |
|---|---|---|
| Euclidean (L2) | root of the summed squared differences | plotted units |
| RMSE | Euclidean / √(number of samples): average size of the difference | plotted units |
| Manhattan (L1) | summed absolute differences | plotted units |
| Chebyshev | largest absolute difference anywhere | plotted units |
| Relative L2 | Euclidean relative to the baseline curve's norm | % |
| Cosine distance | 1 − cosine similarity: shape only, ignores scale | – |
| Spectral angle | angle between the curves as vectors: shape only, standard in spectroscopy | ° |
| Correlation distance | 1 − Pearson r: shape only, ignores scale and offset | – |
| Jensen–Shannon | divergence of the curves taken as distributions (unit area) | bits, 0-1 |
| Wasserstein-1 | how far the distribution must move: a pure shift of 3 nm gives 3 nm | ° or nm |

Fig. 6b uses the normalized profile at 1° steps, as plotted; the polar plot uses the
same profile weighted by solid angle (sin θ), the natural measure for a hemisphere.

**Port 8001, prompts.** Describe a figure; Claude (`claude-opus-5-5`) writes a Python
script that uses this code base. It is saved in `prompt_scripts/`, shown for review
(edit it if you like), and run when you click **Run** (or automatically if ticked).
Its figures go to `prompt_runs/`, its data to its own workbook sheet. Follow-up
prompts revise the last script; **Ask Claude to fix** sends an error back.
- It needs Claude API credentials: `ant auth login` (Anthropic CLI, Claude Console
  account), or set `ANTHROPIC_API_KEY`; then restart the apps.
- Scripts run on this computer with your permissions. They are told to write only
  into their output folder and never to change existing files, but nothing enforces
  that; review a script before running it.
- Both apps listen on 127.0.0.1 only.

**Port 8002, TFB oxidation.** How the metrics and all distances change as TFB turns into
TFB⁺, using `examples/TFB_oxidation/TFB_vs_TFBplus_nk.xlsx` (model values, not
measurements). 23 plots with captions, horizontal axis switchable between Δn of TFB and
the oxidized fraction x; five emission bands 20 nm apart (585-665 nm, 625 nm = device).
First start: about a minute of computing, then cached. Data: workbook sheets
`tfb_nk_input`, `tfb_metrics`, `tfb_distances`.

Amendments to the reasoning (also shown on the page):
- n and k change together (Kramers-Kronig): the sweep is over the oxidized fraction x,
  mixing the dielectric functions; the spreadsheet's light-oxidation case is exactly
  x = 0.033 of case A, which supports this.
- Two polaron-peak scenarios (A ≈ 650 nm, B ≈ 775 nm); x = 1 is an upper bound.
- "Light oxidation is negligible" holds for the optical path only. With the QD dipoles
  7.5 nm from TFB, absorbing TFB quenches them in the near field: at x = 0.033 F rises
  from 1.1 to 2.1 and η_out halves (34 % → 17 %), while the power reaching air per
  dipole falls only ≈3 %. Strongly distance dependent; continuum model, so indicative.
- Angular-shape changes follow Δn (large at 585-605 nm in A, small at 645-665 nm);
  the η_out loss is similar at all wavelengths. No neighbouring wavelength reproduces
  625 nm closely in A: compute with the device's own emission band.
