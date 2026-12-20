"""Wave vectors, Fresnel coefficients and multilayer recursion (Eqs. 1-12)."""
import numpy as np


def kz(n, k0, kappa):
    """z component of the wave vector, first-quadrant root (Eq. 6)."""
    root = np.sqrt((n * k0) ** 2 - np.asarray(kappa) ** 2 + 0j)
    return np.where(root.imag < 0, -root, root)


def interface(n1, kz1, n2, kz2, pol):
    """Amplitude reflection and transmission of one interface (Eq. 8)."""
    if pol == "TM":
        a, b = kz1 / n1 ** 2, kz2 / n2 ** 2
    else:
        a, b = kz1, kz2
    r = (a - b) / (a + b)
    return r, 1 + r


def stack(n_e, layers, n_out, k0, kappa, pol):
    """Total r, t seen from the emitting medium (Eqs. 9, 10).

    layers: [(n, d), ...] ordered from the emitting layer outwards.
    """
    ns = [n_e] + [n for n, _ in layers] + [n_out]
    kzs = [kz(n, k0, kappa) for n in ns]
    r, t = interface(ns[-2], kzs[-2], ns[-1], kzs[-1], pol)
    for i in range(len(layers) - 1, -1, -1):
        ri, ti = interface(ns[i], kzs[i], ns[i + 1], kzs[i + 1], pol)
        phase = np.exp(1j * kzs[i + 1] * layers[i][1])
        den = 1 + ri * r * phase ** 2
        r, t = (ri + r * phase ** 2) / den, ti * t * phase / den
    return r, t


def energy_transmission(t, n_e, n_out, k0, kappa, pol):
    """Energy transmission into a loss-free outer medium (Eq. 12)."""
    kz_out, kz_e = kz(n_out, k0, kappa), kz(n_e, k0, kappa)
    if np.imag(n_out) != 0:
        return np.zeros(np.shape(kappa))
    T = np.abs(t) ** 2 * kz_out.real / np.abs(kz_e)
    if pol == "TM":
        T = T * (n_e / np.real(n_out)) ** 2
    return np.where(np.abs(kz_out.imag) == 0, T, 0.0)
