# qled-angular-el

Angular electroluminescence of thin-film LED stacks, in Python:

- a dipole-emission engine for multilayers, after Neyts, JOSA A 15, 962 (1998);
- a sensitivity analysis of the angular emission pattern, with an interactive web page;
- an inversion that turns a time series of angular patterns into refractive-index
  trajectories of single layers, with dynamic programming.

Four modes, chosen with `MODE` in `config.py` or `--mode` on the command line
(the command line wins):

| Mode | What it does |
|---|---|
| `neyts` (default) | Figs. 7-11 of the paper |
| `device` | out-coupling efficiency into air of a multilayer bottom-emitting device |
| `sensitivity` | angular emission and spectra vs. the refractive indices of ETL, EML, HTL, HIL; batch, or `--serve` for three web apps (ports 8000, 8001, 8002: TFB oxidation); see `output/Archer-AdvOptMat-2021/sensitivity analysis/README.md` and, for all equations and assumptions, `PHYSICS_MODEL.md` next to it |
| `trajectory` | refractive indices against time from a record of angular patterns; see [Trajectory mode](#trajectory-mode) |

    pip install -r requirements.txt
    python main.py                                   # neyts: output/fig7.png ... fig11.png
    python main.py --mode device --stack examples/qdled_conventional.yaml
    python main.py --mode sensitivity --serve        # interactive page: http://127.0.0.1:8000
    python main.py --mode trajectory --demo          # inversion of a synthetic record
    python validate.py                               # all checks, a few minutes
    python main.py -h                                # neyts options
    python main.py --mode device -h                  # device options (same for the other modes)

Needs `numpy` and `matplotlib`; YAML stack files also need `ruamel.yaml` or
PyYAML (`requirements.txt`). JSON stack files need neither.

**Everything in this repository is simulated.** The baseline stack
(`examples/thesis_fig1_14/calibrated.yaml`) uses literature values, with the unknown
thicknesses chosen to reproduce a published out-coupling map; no measured data of our
own devices are included yet.

## Neyts mode

Change parameters in `config.py` (`Params`), or on the command line:

    python main.py --figures 11 --fig11-thickness 1.2 --fig11-position 0.5
    python main.py --n-minus 1.2+7j --layers-plus 1.5:100 --outdir output/run2

Notes
- Contour levels were read from the printed figures; they are set in `plotting.py`.
  If you change the structure strongly, adjust them there.
- The total power F is integrated along a path bent into the complex kappa
  plane (`TotalPower` in `quantities.py`). This covers guided modes, narrow
  modes at weak or zero loss, modes evanescent in the emitter and surface
  plasmons. It replaces the formulas of Eqs. 39-42; `modes.py` (Eqs. 39-40) is
  kept only as a cross-check in `validate.py`.
- The end of the bent path is estimated from the indices and, for metals, the
  layer thicknesses (`_pole_limit`).
- Figs. 7, 8, 11 are sampled on real angles. For loss-free structures Fig. 11
  adds the guided modes with kappa < k_e as dashed lines (power / F, right
  axis); modes evanescent in the emitter have no angle there and are not drawn.
- The TM/TE text and contour label positions are fixed to the paper's layout;
  edit them in `plotting.py` if your curves move.
- **Near absorbing media:** F is integrated far enough out for the nearest
  absorber, including one just beyond a face the dipole sits on. If the dipole
  *touches* an absorbing medium, F diverges: Fig. 11 reports `F = inf` with a
  warning, and its radiative pattern P/F is zero (with `q_radiative = 0` the
  pattern is still drawn).
- Figs. 9 and 10 avoid the bottom face with `min_position`, but not the top one:
  if an absorbing medium touches the **top** face, the y = 1 row of F is a large
  number that depends on the cutoff, not a physical value (for a metal it lies
  far above the highest contour of Fig. 9).

## Device mode

Structure, from the metal to the air:

    outer_top (Al) | layers ... [emitter] ... layers | substrate (glass) | outer_bottom (air)

The thin films are coherent, with the glass half-infinite; the thick glass is
then joined to air incoherently.

### Stack file

Given with `--stack file.yaml` (or `.json`); without it, `DEVICE` in `config.py`
is used (same keys). See `examples/qdled_conventional.yaml`, whose n and k values
are **placeholders to be replaced with measured values**.

```yaml
wavelength_nm: 630
outer_top:    {name: Al, n: 1.37, k: 7.62}      # semi-infinite
layers:                                         # order: Al side -> air side
  - {name: ZnO,         d_nm: 40,  n: 1.90, k: 0}
  - {name: QD,          d_nm: 20,  n: 1.90, k: 0, emitter: true}
  - {name: TFB,         d_nm: 30,  n: 1.70, k: 0}
  - {name: "PEDOT:PSS", d_nm: 40,  n: 1.50, k: 0.02}
  - {name: ITO,         d_nm: 100, n: 1.85, k: 0.01}
substrate:    {name: glass, n: 1.52, k: 0}
outer_bottom: {name: air,   n: 1.00, k: 0}
emitter_position: 0.5
f_h: 0.6667
```

Rules
- Every material needs both `n` and `k`; `k >= 0`. Unknown keys are rejected.
- Exactly one layer has `emitter: true`; its `k` must be 0 and its thickness > 0.
- Any number of layers on each side of the emitter, including none. Layers of
  0 nm are allowed.
- `substrate` and `outer_bottom` must have `k: 0`.
- Quote names that contain `:` (such as `"PEDOT:PSS"`).

Optional keys

```yaml
# finite metal with another medium behind it (instead of semi-infinite)
outer_top: {name: Al, n: 1.37, k: 7.62, d_nm: 100, beyond: {name: air, n: 1.0, k: 0}}

# wavelength-dependent n, k: any n or k may be a list on this grid (linear interpolation)
wavelengths_nm: [580, 630, 680]
#   - {name: ITO, d_nm: 100, n: [1.9, 1.85, 1.8], k: [0.012, 0.01, 0.009]}

sweep:                       # axes of the thickness sweep
  x: {layer: ZnO, min: 10, max: 100, step: 2}
  y: {layer: TFB, min: 10, max: 100, step: 2}

reference:                   # markers on the f_h plot only, never used in a calculation
  - {f_h: 0.6667, eta_out: 0.30, label: "thesis Fig. 1.14d"}
```

### Options

| Option | Effect |
|---|---|
| `--stack FILE` | YAML or JSON layer file |
| `--outdir DIR` | default `output/device` |
| `--no-recycling` | glass to air with T_ga only |
| `--emitter-average N` | average over N positions (midpoints) across the emitter; replaces `emitter_position` |
| `--spectrum CSV` | weight over an EL spectrum (`wavelength_nm,intensity`; header and `#` lines allowed) |
| `--spectrum-points N` | at most N wavelengths are computed (default 21); longer tables are binned |
| `--sweep-x NAME:MIN:MAX:STEP` | first axis of the thickness sweep (nm) |
| `--sweep-y NAME:MIN:MAX:STEP` | second axis |
| `--no-thickness-sweep` | skip it (the f_h sweep costs nothing and is always made) |
| `--spp-boundary N_EFF` | set the TM waveguide / plasmon boundary by hand |
| `--convention kspace` | classify power by in-plane wavevector only (see below), as many transfer-matrix tools and the thesis do |
| `--n-ramp`, `--n-panel`, `--n-evanescent` | quadrature points |
| `--show` | open plot windows |

Options are not abbreviated in device mode. Sweep axes come from the command
line, else the stack file, else `SWEEP` in `config.py` (default ZnO against TFB).

    python main.py --mode device --stack my.yaml --emitter-average 10
    python main.py --mode device --stack my.yaml --no-recycling --no-thickness-sweep
    python main.py --mode device --stack my.yaml --sweep-x ZnO:20:80:5 --sweep-y "PEDOT:PSS:20:60:5"
    python main.py --mode device --stack my.yaml --spectrum el.csv --sweep-x ZnO:20:100:10 --sweep-y TFB:10:80:10

The default example takes about 20 s. A spectrum multiplies the time by the
number of wavelengths, mostly in the thickness sweep.

### Outputs (in `--outdir`)

| File | Content |
|---|---|
| `results.csv` | eta_out and breakdown: weighted by f_h, vertical, horizontal; power into glass and air per polarisation (all as fractions of F) |
| `angular_air.csv`, `.png` | intensity in air per sr and per unit generated power, TE, TM, total, with Lambertians of the same total power and of the same normal intensity |
| `sweep_thickness.csv`, `.png` | eta_out and F against two layer thicknesses |
| `sweep_fh.csv`, `.png` | eta_out and breakdown for f_h from 0 to 1 |
| `run_info.json` | inputs, options, mode indices, window ends, closure |

### Definitions

All powers are relative to the same dipole in an infinite medium of the emitter
index. `F` is the total power the dipole supplies.

- **eta_out = P_air / F**, with vertical dipoles weighted `1 - f_h` and
  horizontal ones `f_h`, in both P_air and F.
- **Averages** over emitter position and spectrum are averages of the *ratio*
  (one photon per exciton), i.e. unit radiative quantum yield. With a quantum
  yield q < 1 the external fraction would be `q P_air / (1 - q + q F)`
  (Eq. 37); the device mode does not compute that.
- **Glass to air:** at each glass-side angle and polarisation the fraction
  reaching air is `T_ga / (1 - R_ga R_sg)`, with R_sg the reflectance of the
  whole film stack seen from the glass.

Breakdown of F (the five parts add up to 1):

| Part | Meaning |
|---|---|
| `air` | reaches air |
| `substrate` | entered the glass but never reaches air: totally reflected light, including what is later absorbed in the films (or lost through the back) after reflection at the glass-air face |
| `waveguide` | in-plane wavevectors between the escape light line and the window end (below) |
| `spp_and_absorption` | absorption of waves below the escape light line, plus everything beyond the window end |
| `back_side` | leaves through a transparent medium behind a finite metal; 0 for semi-infinite metal |

The waveguide window starts at `k0 n_glass` (or the index behind a finite metal
if that is higher). For **TE** it ends at the highest non-metal index. For **TM**
it ends between the plasmon pole(s) and the next TM pole: one plasmon per metal
facing the emitter, taken as the highest-index TM pole(s). If there is no other
TM pole the TM window is empty. The poles found are printed; check them, and use
`--spp-boundary` if you prefer another split. This is a labelling rule: eta_out
and F do not depend on it, and in an absorbing stack "waveguide" contains all
dissipation inside the window.

**k-space convention** (`--convention kspace`). No modes are located; the
in-plane wavevector alone decides the class, and the glass-air interface is
ignored:

| Part | kappa range |
|---|---|
| `air` | into the glass, kappa < k0 n_air (power reaching the glass inside the escape cone) |
| `substrate` | into the glass, k0 n_air < kappa < k0 n_glass |
| `absorption` | absorbed in the films, kappa < k0 n_glass |
| `guided` | k0 n_glass < kappa < k0 n_emitter (includes plasmons with a lower effective index) |
| `evanescent` | kappa > k0 n_emitter |
| `back_side` | as above |

Its `air` is larger than in the default convention, because the 4 % or so lost
at the glass-air face (and the light recycled there) is not counted. The
angular plot always shows the real pattern in air.

**Closure** `|sum of parts / F - 1|` (tolerance 1e-4) compares pieces of F
integrated separately with the bent-path F. It does not test how the part below
the light line divides into air, substrate and absorption; the plane-wave and
energy checks in `validate.py` do.

**Spectrum:** the intensity column is used as the relative number of photons per
nm. If yours is radiant power, multiply by the wavelength first. A measured EL
spectrum already carries the cavity's filtering; the emitter's own (film PL)
spectrum is the better input.

### Not modelled

Absorption in the emitter, absorbing glass, losses at the substrate edges,
anisotropic materials, roughness, and electrical or excitonic losses.

## Trajectory mode

One angular pattern is compatible with many sets of refractive indices: opposite changes
in the two layers next to the emitter nearly cancel. A separate best fit at every time
step can therefore jump. This mode keeps, for every time, all states that agree with the
data within the noise, and picks one path through them by dynamic programming: the
smoothest one that still fits, under a rate bound, a known pristine start and, if asked,
one-way changes. The method is in `microcavity/inversion.py`.

    python main.py --mode trajectory --demo --max-rate 0.25
    python main.py --mode trajectory record.csv --noise 0.005 --max-rate 0.001
    python main.py --mode trajectory record.csv --vary ETL:1.50:1.75 HTL:1.55:1.80 --only-falling HTL

`record.csv` holds normalized intensities I(theta)/I(0), one row per time:

    time,0,10,20,30,40,50,60,70
    0,1,0.9905,0.9572,0.8886,0.7761,0.6246,0.4540,0.2860
    1,...

The output folder receives `trajectory.csv` and `trajectory.png`: the selected trajectory,
the band of values that the data and the hard constraints allow (without the smoothness
term), the independent fits for comparison, and the out-coupling efficiency along the path.

| Option | Effect |
|---|---|
| `--vary ROLE:LOW:HIGH ...` | layers whose real index may change (`ETL`, `EML`, `HTL`, `HIL`) and their range; 9 engine runs per layer and dimension (81 for two layers, 729 for three) |
| `--noise` | standard deviation of I(theta)/I(0), default 0.005 |
| `--max-rate` | largest index change per unit of time |
| `--only-rising`, `--only-falling` | layers whose index may change in one direction only |
| `--start-tolerance`, `--free-start` | how well the pristine indices are known, or not fixed at all |
| `--smoothing` | fixed weight of the smoothness term (default: discrepancy principle) |
| `--stack`, `--step`, `--workers`, `--outdir` | stack file, first index grid, processes, output folder |

What it does not do: it does not remove the ambiguity between two layers whose changes
cancel. In that case the selected path shows too small a change and the band stays wide;
report the band. It assumes that thicknesses and the other layers stay constant.

## PIERS 2027 appendix

    python examples/PIERS2027/appendix_data.py       # all numbers, about 2 minutes on 4 cores
    python examples/PIERS2027/appendix_figures.py    # all figures
    python examples/PIERS2027/abstract_numbers.py    # the numbers quoted in the abstract

The results are stored in `output/PIERS2027/` (CSV, JSON, NumPy arrays and figures).

## Conventions (all modes)

- **Sign of k:** complex index `n + i k` (written `n+kj` on the command line),
  `k >= 0` meaning absorption; time dependence `exp(-i omega t)`, so a wave
  `exp(i kz z)` decays. This is why a metal is `1.2+7j`.
- **Branch of kz:** `kz = sqrt((n k0)^2 - kappa^2)` with `Im kz >= 0` (first
  quadrant for real kappa), also on the complex integration path.
- **Fresnel coefficients (Eq. 8):** TM coefficients are written for the
  (tangential) **magnetic** field, `r = (kz1/n1^2 - kz2/n2^2) / (kz1/n1^2 + kz2/n2^2)`;
  TE coefficients for the tangential electric field, `r = (kz1 - kz2)/(kz1 + kz2)`;
  `t = 1 + r` in both. Energy transmission for TM carries `(n_e/n_out)^2`.
- **Sides:** "+" is towards the substrate and air, "-" towards the Al mirror.
- **Emitter position:** fraction of the emitter thickness measured from its
  **Al-side** interface (`z_-/d_e`, as in the paper); 0 is the face towards Al.
- Angles in air are measured from the substrate normal.

## Files

| File | Content |
|---|---|
| `config.py` | `MODE`, neyts `Params`, device `DEVICE` and `SWEEP` |
| `main.py` | entry point and neyts command line |
| `microcavity/optics.py` | Fresnel and multilayer formulas, Eqs. 1-12 |
| `microcavity/dipole.py` | power densities, Eqs. 19-28 |
| `microcavity/quantities.py` | bent path, total power; integrals of Figs. 7-11 |
| `microcavity/modes.py` | guided modes of loss-free structures (cross-check) |
| `microcavity/plotting.py` | neyts figures |
| `microcavity/stackfile.py` | device input: reading, checking, spectrum |
| `microcavity/device.py` | device physics: escape into air, breakdown, averaging; Eq. 32 |
| `microcavity/quadrature.py` | adaptive real-axis integration |
| `microcavity/mode_search.py` | complex mode poles, for the waveguide / plasmon labels |
| `microcavity/sweeps.py` | thickness and f_h sweeps |
| `microcavity/device_plots.py`, `device_cli.py` | device figures, command line and files |
| `validate.py`, `validate_device.py`, `validate_inversion.py` | checks |
| `microcavity/sensitivity.py`, `sensitivity_cli.py`, `webapps.py`, `workbook.py`, `tfb_oxidation.py` | option 3: calculation and figures, batch, the three web apps, the Excel workbook, the TFB oxidation model |
| `microcavity/inversion.py`, `trajectory_cli.py` | option 4: forward table, candidate sets, dynamic programming, uncertainty band; command line |
| `prompt_scripts/` | scripts written by the prompt app (created on first use) |
| `examples/PIERS2027/`, `output/PIERS2027/` | scripts and results of the PIERS 2027 appendix |
| `examples/Archer-AdvOptMat-2021/` | model counterparts of figures of Archer et al. (2021) |
| `examples/TFB_oxidation/` | n and k of pristine and oxidized TFB (model values, not measurements) |
| `examples/thesis_fig1_14/` | baseline stack files and how they were calibrated |
| `reference/` | stored neyts-mode outputs for the regression check |

## Validation and the stored reference

`validate.py` runs the paper values, cross-checks and 40 stress cases of the neyts mode,
then the device and sensitivity checks, then `validate_inversion.py`: dynamic programming
against all possible paths of small problems, the refinement against the exact solution of
a linear problem, the interpolated forward table against the engine, and synthetic records
with a known answer.

The reference in `reference/` was made from the code before the device mode existed (it
does not cover a dipole on or near a face next to an absorber, where the old results were
wrong; those are checked against direct integration) with numpy 2.5.1 and matplotlib
3.11.1 on macOS arm64. With the same versions the arrays and PNG files must be identical
bit for bit; with others the arrays must agree to 1e-12 and the PNG files are not compared.
`python reference/make_reference.py --force` replaces the reference; do that only after
deciding that the new results are the correct ones.

## License

MIT, see `LICENSE`.
