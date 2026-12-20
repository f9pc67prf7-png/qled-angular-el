"""All user-adjustable parameters (defaults = Neyts, JOSA A 15, 962 (1998), Sec. 4).

Edit the values here, or override them on the command line (python main.py -h).
Lengths are only meaningful relative to the wavelength, so no unit is needed
as long as `wavelength` and layer thicknesses use the same one (e.g. nm).
"""
from dataclasses import dataclass, field

# Which calculation `python main.py` runs; --mode on the command line overrides.
#   "neyts"  : Option 1, Figs. 7-11 of the paper, using Params below
#   "device" : Option 2, multilayer out-coupling efficiency, using DEVICE below
#              or a file given with --stack
#   "sensitivity": Option 3, angular emission vs. refractive indices (batch, or
#              --serve for the web apps on ports 8000 and 8001)
#   "trajectory": Option 4, index trajectories from a time series of angular
#              patterns (microcavity/inversion.py)
MODE = "neyts"


@dataclass
class Params:
    # --- optical structure -------------------------------------------------
    wavelength: float = 600.0            # vacuum wavelength (nm)
    n_e: float = 2.3                     # emitting layer (ZnS), must be real
    n_plus: complex = 1.0 + 0j           # half-infinite medium, +z side (air)
    n_minus: complex = 1.0 + 6j          # half-infinite medium, -z side (Al)
    # Optional extra layers [(index, thickness_nm), ...], ordered from the
    # emitting layer outwards.
    layers_plus: list = field(default_factory=list)
    layers_minus: list = field(default_factory=list)

    # --- emitter -------------------------------------------------------------
    # "random", "perpendicular", "parallel", or an angle to the z axis (deg)
    orientation: object = "random"
    # Radiative quantum efficiency Gr/(Gr+Gnr) used for Figs. 10 and 11.
    # 1 = purely radiative decay (paper); 0 = non-radiative decay dominates.
    q_radiative: float = 1.0

    # --- contour maps (Figs. 7-10) ------------------------------------------
    thickness_min: float = 0.02          # n_e d_e / lambda
    thickness_max: float = 2.0
    n_thickness: int = 199
    n_position: int = 81                 # z_-/d_e from 0 to 1
    min_position: float = 0.005          # avoids the divergence of F at z_- = 0

    # --- angular plot (Fig. 11) ----------------------------------------------
    fig11_thickness: float = 0.73        # n_e d_e / lambda
    fig11_position: float = 1.0          # z_-/d_e

    # --- numerics -------------------------------------------------------------
    n_ramp: int = 60                     # points on each slope of the bent path
    n_panel: int = 24                    # points per panel of the bent path
    n_evanescent: int = 400              # points on the real tail


# --- Option 2 (--mode device) ------------------------------------------------
# Same keys as a --stack file (see README and examples/qdled_conventional.yaml).
# Layers run from the Al side to the air side; index = n + i*k, thickness in nm.
#
# EVERY n AND k VALUE BELOW IS A PLACEHOLDER: REPLACE WITH MEASURED VALUES.
DEVICE = {
    "wavelength_nm": 630,
    "outer_top": {"name": "Al", "n": 1.37, "k": 7.62},       # semi-infinite metal
    "layers": [
        {"name": "ZnO", "d_nm": 40, "n": 1.90, "k": 0},
        {"name": "QD", "d_nm": 20, "n": 1.90, "k": 0, "emitter": True},
        {"name": "TFB", "d_nm": 30, "n": 1.70, "k": 0},
        {"name": "PEDOT:PSS", "d_nm": 40, "n": 1.50, "k": 0.02},
        {"name": "ITO", "d_nm": 100, "n": 1.85, "k": 0.01},
    ],
    "substrate": {"name": "glass", "n": 1.52, "k": 0},       # thick, incoherent
    "outer_bottom": {"name": "air", "n": 1.00, "k": 0},
    "emitter_position": 0.5,     # fraction of the emitter, from its Al-side face
    "f_h": 0.6667,               # horizontal-dipole fraction; 2/3 = isotropic
}

# Default thickness sweep (nm), used if neither --sweep-x/-y nor the stack file set one.
SWEEP = {
    "x": {"layer": "ZnO", "min": 10, "max": 100, "step": 2},     # ETL
    "y": {"layer": "TFB", "min": 10, "max": 100, "step": 2},     # HTL
}
