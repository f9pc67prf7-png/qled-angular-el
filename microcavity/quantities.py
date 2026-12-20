"""Integrated and angular quantities shown in Figs. 7-11."""
import warnings

import numpy as np

from .dipole import Cavity
from .modes import guided_modes, is_lossless


def _midpoints(a, b, n):
    h = (b - a) / n
    return a + h * (np.arange(n) + 0.5), h


def _escape_grid(cav):
    """Grid kappa = k_max sin(theta) covering the escape cone into n_plus."""
    k_max = min(np.real(cav.p.n_plus) * cav.k0, cav.ke)
    th, h = _midpoints(0, np.pi / 2, 600)
    return k_max * np.sin(th), 2 * k_max ** 2 * np.sin(th) * np.cos(th) * h


def perpendicular_intensity(cav, d_e, z_minus):
    """P_+(alpha = 0) per steradian in medium n_plus (Eq. 18), Fig. 7."""
    kappa = np.array([1e-6 * cav.k0])
    K = cav.directed_density(kappa, cav.coefficients(kappa), d_e, z_minus)
    k_plus = np.real(cav.p.n_plus) * cav.k0
    return (k_plus ** 2 / np.pi * (K["TM"] + K["TE"]))[:, 0]


def emission_out(cav, d_e, z_minus):
    """Integral of K_+,T over the escape cone, Fig. 8."""
    kappa, weight = _escape_grid(cav)
    K = cav.directed_density(kappa, cav.coefficients(kappa), d_e, z_minus)
    return (K["TM"] + K["TE"]) @ weight


def _pole_limit(p, k0, d_e_min):
    """Re(kappa) beyond which no guided mode or surface plasmon is expected."""
    layers = list(p.layers_minus)[::-1], list(p.layers_plus)
    ns = ([p.n_minus] + [n for n, _ in layers[0]] + [p.n_e]
          + [n for n, _ in layers[1]] + [p.n_plus])
    ds = ([None] + [d for _, d in layers[0]] + [d_e_min]
          + [d for _, d in layers[1]] + [None])
    eps = [complex(n) ** 2 for n in ns]
    top = max(abs(np.real(n)) for n in ns) * k0
    for i in range(len(ns) - 1):
        e1, e2 = eps[i], eps[i + 1]
        if min(e1.real, e2.real) >= 0 or abs(e1 + e2) == 0 or e1 == e2:
            continue
        top = max(top, abs(np.sqrt(e1 * e2 / (e1 + e2))) * k0)
        # coupled plasmons of a thin film or gap: kappa ~ ln|..| / thickness
        coupling = abs(np.log(abs((e1 - e2) / (e1 + e2))))
        for d in (ds[i], ds[i + 1]):
            if d:
                top = max(top, coupling / d)
    return 1.5 * top


def absorber_distances(p, d_e, z_minus):
    """Distance from the dipole to the first absorbing medium, per side that has one.

    Only absorption (Im n^2 != 0, so not a loss-free metal) gives Re K at large
    kappa, decaying as exp(-2 kappa distance): the shortest of these distances
    sets how far the real tail of F must run, and at zero F diverges.
    z_minus may be an array.
    """
    found = []
    for dist, layers, n_out in ((d_e - z_minus, p.layers_plus, p.n_plus),
                                (z_minus, p.layers_minus, p.n_minus)):
        between = 0.0                   # loss-free material in front of the absorber
        for n, d in [*layers, (n_out, None)]:
            if d != 0 and np.real(n) * np.imag(n) != 0:
                found.append(dist + between)
                break
            between += d or 0.0
    return found


def _gauss(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return a + (x + 1) * (b - a) / 2, w * (b - a) / 2


def bent_path(a, b, h, n_ramp, n_panel, cluster=False):
    """Nodes and dkappa^2 weights from a down to Im(kappa) = -h, along, up to b.

    Needs b - a > 4 h. `cluster` packs points quadratically at a and b, for
    paths that start or end on a square-root branch point (a light line).
    """
    ramp = 2 * h
    # bent part: panels no wider than 4h, so points grow with its length
    panels = int(np.ceil((b - a - 2 * ramp) / (4 * h)))
    edges = np.concatenate([[a], np.linspace(a + ramp, b - ramp, panels + 1), [b]])
    depths = np.concatenate([[0], np.full(panels + 1, h), [0]])
    kappa, weight = [], []
    last = len(edges) - 2
    for i in range(len(edges) - 1):
        n = n_ramp if i in (0, last) else n_panel
        t, wt = _gauss(0, 1, n)
        if cluster and i == 0:
            t, wt = t ** 2, 2 * t * wt
        elif cluster and i == last:
            t, wt = 1 - (1 - t) ** 2, 2 * (1 - t) * wt
        start = edges[i] - 1j * depths[i]
        step = edges[i + 1] - 1j * depths[i + 1] - start
        k = start + step * t
        kappa.append(k)
        weight.append(2 * k * step * wt)
    return np.concatenate(kappa), np.concatenate(weight)


def real_tail(k_m, z_min, n):
    """Nodes and weights on the real axis from k_m, kappa = k_m cosh(u).

    Evanescent waves decay as exp(-2 kappa z), which sets where to stop.
    """
    k_top = max(4 * k_m, 15 / z_min)
    u, wu = _gauss(0, np.arccosh(k_top / k_m), n)
    return k_m * np.cosh(u), 2 * k_m ** 2 * np.cosh(u) * np.sinh(u) * wu


class TotalPower:
    """F = Re integral of K over kappa^2 from 0 to infinity (Eq. 14), Fig. 9.

    Mode poles lie on or just above the real axis, so up to kappa_m the path
    runs below it: down a slope, along Im(kappa) = -h, and back up. By Cauchy's
    theorem F is unchanged, and guided modes (Eqs. 39, 40), narrow modes (Sec.
    3B) and surface plasmons are included without locating them. The rest of
    the path is real. Coefficients are cached between thicknesses.

    d_e_min: smallest emitter thickness that will be evaluated (it sets the end
    of the bent path when the emitter is a narrow gap next to a metal).
    """

    def __init__(self, cav, z_min, d_e_min=None, depth=0.05, reach=1.0):
        p = cav.p
        if d_e_min is None:
            d_e_min = cav.thickness(p.thickness_min)
        k_m = reach * _pole_limit(p, cav.k0, d_e_min)
        bent = bent_path(0, k_m, depth * cav.ke, p.n_ramp, p.n_panel)
        tail = real_tail(k_m, z_min, p.n_evanescent)
        self.cav = cav
        self.k_m = k_m
        self.kappa = np.concatenate([bent[0], tail[0]])
        self.weight = np.concatenate([bent[1], tail[1]])
        self.coef = cav.coefficients(self.kappa)

    def __call__(self, d_e, z_minus):
        K = self.cav.total_density(self.kappa, self.coef, d_e, z_minus, real=False)
        return (K @ self.weight).real


def contour_maps(p, progress=True):
    """All data of Figs. 7-10; arrays have shape (n_position, n_thickness)."""
    cav = Cavity(p)
    x = np.linspace(p.thickness_min, p.thickness_max, p.n_thickness)
    y = np.linspace(0, 1, p.n_position)
    pos = np.clip(y, p.min_position, 1.0)
    z_min = max(p.min_position * cav.thickness(x[0]), 1e-3 * p.wavelength / cav.n_e)
    total = TotalPower(cav, z_min, cav.thickness(x[0]))
    P0, E, F = (np.empty((len(y), len(x))) for _ in range(3))
    for i, scaled in enumerate(x):
        d = cav.thickness(scaled)
        P0[:, i] = perpendicular_intensity(cav, d, y * d)
        E[:, i] = emission_out(cav, d, y * d)
        F[:, i] = total(d, np.maximum(pos * d, z_min))
        if progress and (i + 1) % 20 == 0:
            print(f"  thickness {i + 1}/{len(x)}")
    q = p.q_radiative
    E_rad = E / (1 - q + q * F)                    # Eq. (37)
    return {"x": x, "y": y, "P0": P0, "E": E, "F": F, "E_rad": E_rad}


def angular_pattern(p, n_angles=3601):
    """P(alpha_e)/F inside the emitting medium, Fig. 11."""
    cav = Cavity(p)
    d = cav.thickness(p.fig11_thickness)
    z = p.fig11_position * d
    z_min = 1e-3 * p.wavelength / cav.n_e
    positive = [v for v in (z, d - z) if v > z_min]
    # `positive` leaves out a face the dipole is on, but an absorber just beyond
    # that face (or at it) still decides how far the tail of F must run
    absorber = min(absorber_distances(p, d, z), default=np.inf)
    if absorber <= 1e-9 * d:
        warnings.warn("the dipole touches an absorbing medium: F diverges "
                      "(and P/F vanishes unless q_radiative = 0)")
        F = np.inf
    else:
        F = TotalPower(cav, min(min(positive, default=z_min), absorber), d)(d, z)[0]
    q = p.q_radiative
    scale = 1.0 if q == 0 else 1 / (1 - q + q * F)         # Eq. (38)
    alpha, h = _midpoints(0, 180, n_angles - 1)
    kappa = cav.ke * np.sin(np.radians(alpha))
    coef = cav.coefficients(kappa)
    out = {"alpha": alpha, "F": F, "modes": []}
    if is_lossless(p):      # delta peaks: report their integrated power / F
        out["modes"] = [(pol, np.degrees(np.arcsin(k / cav.ke)), scale * power[0])
                        for pol, k, power in guided_modes(cav, d, z)]
    for pol in ("TM", "TE"):
        out[pol] = np.empty_like(alpha)
    for side, mask in (("+", alpha < 90), ("-", alpha > 90), ("+", alpha == 90)):
        K = cav.directed_density(kappa, coef, d, z, side, transmitted=False)
        for pol in ("TM", "TE"):
            value = cav.ke ** 2 * np.abs(np.cos(np.radians(alpha))) / np.pi * K[pol][0]
            out[pol][mask] = scale * value[mask]
    return out
