"""Power densities of a dipole in the cavity (Eqs. 14-38)."""
import numpy as np

from .optics import kz, stack, energy_transmission

# (polarisation, orientation, const, beta, sign) of Eqs. (19), (20), (22)
CHANNELS = (
    ("TM", "perp", 3 / 4, "kappa", +1),
    ("TM", "par", 3 / 8, "kz", -1),
    ("TE", "par", 3 / 8, "ke", +1),
)


def orientation_weights(orientation):
    """Weights of the perpendicular and parallel dipole (Eqs. 23, 24)."""
    named = {"random": 1 / 3, "perpendicular": 1.0, "parallel": 0.0}
    if orientation in named:
        w = named[orientation]
    else:
        w = np.cos(np.radians(float(orientation))) ** 2
    return {"perp": w, "par": 1 - w}


class Cavity:
    def __init__(self, p):
        if np.imag(p.n_e) != 0:
            raise ValueError("n_e must be real (loss-free emitting layer)")
        self.p = p
        self.n_e = float(np.real(p.n_e))
        self.k0 = 2 * np.pi / p.wavelength
        self.ke = self.n_e * self.k0
        self.weights = orientation_weights(p.orientation)

    def thickness(self, scaled):
        """d_e from the scaled thickness n_e d_e / lambda."""
        return scaled * self.p.wavelength / self.n_e

    def coefficients(self, kappa):
        """r and t of both stacks for TM and TE; independent of d_e and z."""
        p, out = self.p, {}
        for pol in ("TM", "TE"):
            for side, layers, n in (("+", p.layers_plus, p.n_plus),
                                    ("-", p.layers_minus, p.n_minus)):
                out[pol, side] = stack(self.n_e, layers, n, self.k0, kappa, pol)
        return out

    def _beta(self, name, kappa, kz_e):
        return {"kappa": kappa, "kz": kz_e, "ke": self.ke}[name]

    def _phases(self, kz_e, d_e, z_minus):
        zm = np.atleast_1d(z_minus)[:, None]
        return (np.exp(2j * kz_e * (d_e - zm)),   # towards +z
                np.exp(2j * kz_e * zm))           # towards -z

    def total_density(self, kappa, coef, d_e, z_minus, real=True, channels=CHANNELS):
        """K(kappa) per unit dkappa^2, shape (len(z_minus), len(kappa))."""
        kz_e = kz(self.n_e, self.k0, kappa)
        ep, em = self._phases(kz_e, d_e, z_minus)
        K = 0
        for pol, ori, const, beta, s in channels:
            ap, am = coef[pol, "+"][0] * ep, coef[pol, "-"][0] * em
            b2 = self._beta(beta, kappa, kz_e) ** 2
            term = b2 / (self.ke ** 3 * kz_e) * (1 + s * ap) * (1 + s * am) / (1 - ap * am)
            K = K + self.weights[ori] * const * (term.real if real else term)
        return K

    def directed_density(self, kappa, coef, d_e, z_minus, side="+", transmitted=True,
                         channels=CHANNELS):
        """K_side (or K_side,T) for plane waves in the emitter (Eqs. 26, 27).

        Returns {"TM": array, "TE": array}; requires kappa < k_e.
        """
        kz_e = kz(self.n_e, self.k0, kappa)
        ep, em = self._phases(kz_e, d_e, z_minus)
        n_out = self.p.n_plus if side == "+" else self.p.n_minus
        out = {"TM": 0.0, "TE": 0.0}
        for pol, ori, const, beta, s in channels:
            ap, am = coef[pol, "+"][0] * ep, coef[pol, "-"][0] * em
            r, t = coef[pol, side]
            other = am if side == "+" else ap
            if transmitted:
                flux = energy_transmission(t, self.n_e, n_out, self.k0, kappa, pol)
            else:
                flux = 1 - np.abs(r) ** 2
            b2 = np.abs(self._beta(beta, kappa, kz_e)) ** 2
            K = (const * b2 / (self.ke ** 3 * kz_e.real) * 0.5
                 * np.abs(1 + s * other) ** 2 / np.abs(1 - ap * am) ** 2 * flux)
            out[pol] = out[pol] + self.weights[ori] * K
        return out
