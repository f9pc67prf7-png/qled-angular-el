"""Complex mode poles of a multilayer, to separate waveguide and plasmon power.

A bound mode is a pole of the transmission coefficient t of the whole structure,
i.e. a root of 1/t. That function has no nearby poles and does not depend on
where the emitter sits, so Newton iteration from a row of starting values finds
every mode. Only used for labelling: F itself needs no mode positions.
"""
from dataclasses import dataclass

import numpy as np

from .optics import stack


@dataclass
class Mode:
    pol: str
    n_eff: complex          # kappa / k0


def _roots(structure, k0, pol, seeds):
    n_in, layers, n_out = structure

    def inverse_t(kappa):
        return 1 / stack(n_in, layers, n_out, k0, kappa, pol)[1]

    kappa = seeds * k0
    step = np.full(kappa.shape, np.inf, complex)
    h = 1e-6 * k0
    with np.errstate(all="ignore"):
        for _ in range(60):
            slope = (inverse_t(kappa + h) - inverse_t(kappa - h)) / (2 * h)
            step = inverse_t(kappa) / slope
            step = np.where(np.isfinite(step), step, 0.3j * k0)
            size = np.abs(step)
            step = np.where(size > 0.05 * k0, step * 0.05 * k0 / size, step)
            kappa = kappa - step
    return kappa[np.abs(step) < 1e-8 * k0] / k0


def find_modes(device):
    """Bound modes with Re(n_eff) above the escape region, sorted by n_eff."""
    cav, p = device.cav, device.cav.p
    minus = [(n, d) for n, d in p.layers_minus if d > 0]
    plus = [(n, d) for n, d in p.layers_plus if d > 0]
    layers = minus[::-1] + [(cav.n_e, device.d)] + plus
    ns = [p.n_minus, p.n_plus] + [n for n, _ in layers]
    low = device.k_rad / cav.k0
    top = max(abs(np.real(n)) for n in ns)
    estimates = []                                  # single-interface plasmons
    for a in ns:
        for b in ns:
            e1, e2 = complex(a) ** 2, complex(b) ** 2
            if e1.real < 0 < e2.real and e1 + e2 != 0:
                estimates.append(np.sqrt(e1 * e2 / (e1 + e2)))
    reach = max([2 * top] + [1.5 * abs(e.real) for e in estimates])
    high = max(min(device.total.k_m / cav.k0, reach), low + 0.1)
    row = np.arange(low + 0.004, high, 0.02)
    # the higher rows catch heavily damped plasmons (metals near resonance)
    seeds = np.concatenate([row + 0.002j, row + 0.05j, row[::2] + 0.25j, row[::2] + 0.5j,
                            np.array(estimates, complex)])
    # light lines are branch points, where 1/t can vanish trivially
    lines = np.array([complex(n).real for n in ns])
    modes = []
    for pol in ("TE", "TM"):
        kept = []
        found = _roots((p.n_minus, layers, p.n_plus), cav.k0, pol, seeds)
        for n_eff in sorted(found, key=lambda v: v.real):
            if not (low + 1e-4 < n_eff.real < high + 1 and -1e-5 < n_eff.imag < 1):
                continue
            if np.min(np.abs(n_eff - lines)) < 1e-4:
                continue
            if all(abs(n_eff - other) > 1e-4 for other in kept):
                kept.append(complex(n_eff))
        modes += [Mode(pol, v) for v in sorted(kept, key=lambda v: -v.real)]
    return modes
