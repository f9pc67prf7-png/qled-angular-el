# Baseline stack, and how it was calibrated

The baseline is the red QD-LED stack of Fig. 1.14 in: Z. Liao, *Quantum Dot Light-Emitting
Devices: From Efficiency Enhancement and Miniaturization to Integration*, Ph.D. thesis, The
Hong Kong University of Science and Technology, 2026 (PDF page 47).

| File | Purpose |
|---|---|
| `normative.yaml` | Fig. 1.14 structure with thesis and literature values only, nothing fitted |
| `calibrated.yaml` | **the baseline of this repository**: the same with the unknowns (Al data set, QD and PEDOT:PSS thickness, ITO index) chosen among literature values to reproduce Fig. 1.14 b and d |
| `digitize.py` | reads the two panels from the figure image (pixel positions measured on PDF page 47) |
| `compare.py` | model vs. digitized figure: map, breakdown, metrics, comparison figure |
| `calibrate.py` | scores every combination of literature values (`--grid full` or `refine`) |

The values read from the figure (`digitized_fig1_14b.csv`, `digitized_fig1_14d.csv`) are not
included, because the copyright of the thesis is with its author. `compare.py` and
`calibrate.py` need them; `digitize.py` recreates them from a copy of the thesis. All
comparisons use the thesis's classification by in-plane wavevector (`--convention kspace`).

`calibrated.yaml` reproduces the out-coupling map to 0.7 percentage points rms and the power
breakdown to 0.5 points. These panels were used to choose its values, so this is a
calibration, not an independent test. `normative.yaml`, where nothing was fitted, is 3.6 and
1.3 points away.
