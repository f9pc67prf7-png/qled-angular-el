"""Discrete guided modes of loss-free structures (Eqs. 39, 40).

Handles modes with real k_z in the emitting layer (kappa < k_e). Modes that are
evanescent there (a layer with index above n_e, or surface plasmons) are not
handled, and a warning is issued where such a structure is possible.
"""
import warnings

import numpy as np

from .optics import kz, stack


def is_lossless(p):
    layers = list(p.layers_plus) + list(p.layers_minus)
    ns = [p.n_plus, p.n_minus] + [n for n, _ in layers]
    return all(np.imag(n) == 0 for n in ns)


def _a(cav, kappa, pol, d_e):
    p = cav.p
    rp = stack(cav.n_e, p.layers_plus, p.n_plus, cav.k0, kappa, pol)[0]
    rm = stack(cav.n_e, p.layers_minus, p.n_minus, cav.k0, kappa, pol)[0]
    return rp * rm * np.exp(2j * kz(cav.n_e, cav.k0, kappa) * d_e), rp


def find_modes(cav, pol, d_e, samples=20000):
    """kappa values with a = 1 between the outer-medium light lines and k_e."""
    p = cav.p
    ns = [p.n_plus, p.n_minus] + [n for n, _ in list(p.layers_plus) + list(p.layers_minus)]
    if any(np.imag(n) != 0 or abs(n) > cav.n_e for n in ns):
        warnings.warn("guided modes with kappa > k_e may exist and are not included")
    k_low = max(np.real(p.n_plus), np.real(p.n_minus)) * cav.k0
    if k_low >= cav.ke:
        return np.array([])
    # kappa = k_e sin(theta), points clustered at the cutoff k_low so that newly
    # born modes are found; stop short of the trivial root at k_z = 0
    u = np.linspace(0, 1, samples + 2)[1:-1]
    low = np.arcsin(k_low / cav.ke)
    th = low + (np.pi / 2 - low) * u ** 4
    a = _a(cav, cav.ke * np.sin(th), pol, d_e)[0]
    phase = np.angle(a)
    # sign changes through 0 (not the jump at +-pi)
    idx = np.nonzero((np.signbit(phase[:-1]) != np.signbit(phase[1:]))
                     & (np.abs(np.diff(phase)) < np.pi))[0]
    lo, hi = th[idx], th[idx + 1]
    for _ in range(50):
        mid = (lo + hi) / 2
        pm = np.angle(_a(cav, cav.ke * np.sin(mid), pol, d_e)[0])
        left = np.signbit(pm) == np.signbit(phase[idx])
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    kappa = cav.ke * np.sin((lo + hi) / 2)
    return kappa[np.abs(_a(cav, kappa, pol, d_e)[0] - 1) < 1e-6]


def guided_modes(cav, d_e, z_minus):
    """[(pol, kappa_m, power per z_minus)] for every guided mode (Eq. 40)."""
    from .dipole import CHANNELS

    z = np.atleast_1d(z_minus)[:, None]
    found = []
    for pol in ("TM", "TE"):
        km = find_modes(cav, pol, d_e)
        if km.size == 0:
            continue
        kz_e = kz(cav.n_e, cav.k0, km).real
        # |d phi / d kappa^2| by central difference
        h = 1e-7 * (cav.ke ** 2 - km ** 2)
        up = _a(cav, np.sqrt(km ** 2 + h), pol, d_e)[0]
        down = _a(cav, np.sqrt(km ** 2 - h), pol, d_e)[0]
        slope = np.abs(np.angle(up / down) / (2 * h))
        a_plus = _a(cav, km, pol, d_e)[1] * np.exp(2j * kz_e * (d_e - z))
        power = 0
        for channel_pol, ori, const, beta, s in CHANNELS:
            if channel_pol != pol:
                continue
            b2 = np.broadcast_to(cav._beta(beta, km, kz_e) ** 2, km.shape)
            term = (2 * np.pi * const * b2 / (cav.ke ** 3 * kz_e)
                    * (1 + s * a_plus.real) / slope)
            power = power + cav.weights[ori] * term
        found += [(pol, k, power[:, i]) for i, k in enumerate(km)]
    return found


def guided_power(cav, d_e, z_minus):
    """Power into all guided modes, one value per z_minus."""
    zero = np.zeros(np.atleast_1d(z_minus).shape[0])
    return sum((power for _, _, power in guided_modes(cav, d_e, z_minus)), zero)
