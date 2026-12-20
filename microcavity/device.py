"""Multilayer device: power per dipole channel, escape into air, breakdown.

The thin films are treated coherently with the substrate (glass) half-infinite
on the "+" side and the metal on the "-" side, exactly as in the neyts mode.
The thick substrate is then joined to the air incoherently.

All powers are relative to the dipole in an infinite emitter medium, and are
arrays of shape (3 channels, n emitter positions). The channels are the three
non-zero (polarisation, orientation) pairs, in the order of dipole.CHANNELS.
"""
from dataclasses import dataclass

import numpy as np

from . import mode_search
from .dipole import CHANNELS, Cavity
from .optics import energy_transmission, interface, kz, stack
from .quadrature import integrate
from .quantities import TotalPower, absorber_distances, bent_path, real_tail
from .stackfile import StackError, build_params

CHANNEL_NAMES = ("vertical_TM", "horizontal_TM", "horizontal_TE")
PARTS = ("air", "substrate", "waveguide", "spp_abs", "back")
# --convention kspace: split by in-plane wavevector only (see breakdown_kspace)
KSPACE_PARTS = ("air", "substrate", "absorption", "guided", "evanescent", "back")
CONVENTIONS = {"modes": PARTS, "kspace": KSPACE_PARTS}
CLOSURE_TOLERANCE = 1e-4        # |sum of the parts / F - 1|


def channel_weights(f_h):
    """Weights of the channels for a horizontal-dipole fraction f_h."""
    return np.array([1 - f_h, f_h, f_h], float)


def is_metal(n):
    return np.real(complex(n) ** 2) < 0


@dataclass
class Numerics:
    n_ramp: int = 60            # points on each slope of a bent path
    n_panel: int = 24           # points per panel of a bent path
    n_evanescent: int = 400     # points on the real tail
    depth: float = 0.05         # depth of the bent path, in units of k_e
    reach: float = 1.0          # moves the end of the bent path
    atol: float = 1e-7          # real-axis (adaptive) integrals


class Device:
    """One structure at one wavelength, for several emitter positions."""

    def __init__(self, p, d_e, positions, n_air, numerics=None, recycling=True):
        self.numerics = numerics or Numerics()
        self.cav = Cavity(p)
        self.cav.weights = {"perp": 1.0, "par": 1.0}    # channels stay unweighted
        self.d = float(d_e)
        self.z = np.atleast_1d(np.asarray(positions, float)) * self.d  # from "-" face
        self.n_air = float(n_air)
        self.recycling = recycling
        k0 = self.cav.k0
        self.k_sub = np.real(p.n_plus) * k0
        self.k_air = min(self.n_air, np.real(p.n_plus)) * k0
        self.k_top = np.real(p.n_minus) * k0 if np.imag(p.n_minus) == 0 else 0.0
        self.k_rad = max(self.k_sub, self.k_top)  # above this nothing escapes
        self.z_min = self._nearest_absorber()
        self._total = None

    def _nearest_absorber(self):
        """Shortest distance from any dipole position to an absorbing medium."""
        distances = absorber_distances(self.cav.p, self.d, self.z)
        if any(np.any(v <= 1e-9 * self.d) for v in distances):
            raise StackError("the dipole touches an absorbing medium, where F diverges: "
                             "move emitter_position away from that face")
        return min((float(v.min()) for v in distances), default=self.d)

    # --- total power -------------------------------------------------------
    @property
    def total(self):
        """The bent-path nodes of quantities.TotalPower."""
        if self._total is None:
            num = self.numerics
            self._total = TotalPower(self.cav, self.z_min, self.d, num.depth, num.reach)
        return self._total

    def _integral(self, kappa, weight, coef, channel):
        K = self.cav.total_density(kappa, coef, self.d, self.z, real=False,
                                   channels=(channel,))
        return (K @ weight).real

    def total_power(self):
        """F per channel, Eq. (14), on the bent path."""
        t = self.total
        return np.array([self._integral(t.kappa, t.weight, t.coef, ch) for ch in CHANNELS])

    def window(self, a, b, channel):
        """Part of F from kappa = a to b (None: infinity), also on a bent path."""
        p, num, k_m = self.cav.p, self.numerics, self.total.k_m
        stop = k_m if b is None else b
        parts = []
        if stop - a > 1e-9 * k_m:
            h = min(num.depth * self.cav.ke, (stop - a) / 8)
            parts.append(bent_path(a, stop, h, p.n_ramp, p.n_panel, cluster=True))
        if b is None:
            parts.append(real_tail(max(a, k_m), self.z_min, p.n_evanescent))
        if not parts:
            return np.zeros(len(self.z))
        kappa = np.concatenate([k for k, _ in parts])
        weight = np.concatenate([w for _, w in parts])
        return self._integral(kappa, weight, self.cav.coefficients(kappa), channel)

    # --- power into the outer media (real kappa) ---------------------------
    def transmitted(self, kappa, coef, side="+"):
        """Power density into the half-infinite medium on `side`, (3, nz, nk)."""
        cav, p = self.cav, self.cav.p
        n_out = p.n_plus if side == "+" else p.n_minus
        out = np.zeros((len(CHANNELS), len(self.z), len(kappa)))
        if np.imag(n_out) != 0:
            return out
        inside = kappa < np.real(n_out) * cav.k0
        for mask, evanescent in ((inside & (kappa < cav.ke), False),
                                 (inside & (kappa >= cav.ke), True)):
            if not mask.any():
                continue
            part = {key: (r[mask], t[mask]) for key, (r, t) in coef.items()}
            for c, channel in enumerate(CHANNELS):
                if evanescent:
                    value = self._evanescent(kappa[mask], part, channel, side)
                else:
                    value = cav.directed_density(kappa[mask], part, self.d, self.z, side,
                                                 channels=(channel,))[channel[0]]
                out[c][:, mask] = value
        return out

    def _evanescent(self, kappa, coef, channel, side):
        """Eq. (32): waves evanescent in the emitter, plane in the outer medium."""
        cav = self.cav
        pol, _, const, beta, s = channel
        kz_e = kz(cav.n_e, cav.k0, kappa)
        ep, em = cav._phases(kz_e, self.d, self.z)
        ap, am = coef[pol, "+"][0] * ep, coef[pol, "-"][0] * em
        other, near = (am, ep) if side == "+" else (ap, em)
        n_out = cav.p.n_plus if side == "+" else cav.p.n_minus
        flux = energy_transmission(coef[pol, side][1], cav.n_e, n_out, cav.k0, kappa, pol)
        b2 = np.abs(cav._beta(beta, kappa, kz_e)) ** 2
        return (const * b2 / (cav.ke ** 3 * np.abs(kz_e)) * 0.5
                * np.abs(1 + s * other) ** 2 / np.abs(1 - ap * am) ** 2
                * flux * np.abs(near))          # |near| = decay up to the interface

    # --- substrate to air --------------------------------------------------
    def escape(self, kappa):
        """Fraction of the power in the substrate that reaches air, per polarisation.

        Incoherent substrate: T_ga / (1 - R_ga R_sg); without recycling T_ga.
        """
        cav, p = self.cav, self.cav.p
        n_g, k0 = p.n_plus, cav.k0
        kz_g, kz_a = kz(n_g, k0, kappa), kz(self.n_air, k0, kappa)
        from_glass = list(p.layers_plus)[::-1] + [(cav.n_e, self.d)] + list(p.layers_minus)
        out = {}
        for pol in ("TM", "TE"):
            R_ga = np.abs(interface(n_g, kz_g, self.n_air, kz_a, pol)[0]) ** 2
            T_ga = np.where(kappa < self.k_air, 1 - R_ga, 0.0)
            if self.recycling:
                R_sg = np.abs(stack(n_g, from_glass, p.n_minus, k0, kappa, pol)[0]) ** 2
                # R_sg <= 1, so the denominator is at least T_ga
                den = np.maximum(1 - R_ga * R_sg, T_ga)
                T_ga = np.where(T_ga > 0, T_ga / np.where(T_ga > 0, den, 1.0), 0.0)
            out[pol] = T_ga
        return out

    def air_density(self, kappa, coef):
        fraction = self.escape(kappa)
        per_channel = np.array([fraction[ch[0]] for ch in CHANNELS])
        return self.transmitted(kappa, coef, "+") * per_channel[:, None, :]

    def _edges(self, upper):
        """0, upper and every light line in between."""
        p = self.cav.p
        ns = [p.n_plus, p.n_minus, self.cav.n_e, self.n_air]
        ns += [n for n, _ in list(p.layers_plus) + list(p.layers_minus)]
        marks = {abs(np.real(n)) * self.cav.k0 for n in ns}
        return sorted({0.0, upper, *(m for m in marks if 0 < m < upper * (1 - 1e-9))})

    def air_power(self):
        """Power reaching air per channel."""
        f = lambda k: self.air_density(k, self.cav.coefficients(k))
        return integrate(f, self._edges(self.k_air), self.numerics.atol)

    def radiative(self):
        """Integrals over 0 < kappa < k_rad: supplied, into substrate, back, air."""
        def f(kappa):
            coef = self.cav.coefficients(kappa)
            supplied = np.array([self.cav.total_density(kappa, coef, self.d, self.z,
                                                        channels=(ch,))
                                 for ch in CHANNELS])
            glass = self.transmitted(kappa, coef, "+")
            back = self.transmitted(kappa, coef, "-")
            fraction = self.escape(kappa)
            per_channel = np.array([fraction[ch[0]] for ch in CHANNELS])
            return np.stack([supplied, glass, back, glass * per_channel[:, None, :]])

        return integrate(f, self._edges(self.k_rad), self.numerics.atol)

    def glass_cone(self):
        """Power into the substrate inside the air light line, per channel.

        This is "air" in the k-space convention: the glass-air interface is ignored.
        """
        f = lambda k: self.transmitted(k, self.cav.coefficients(k), "+")
        return integrate(f, self._edges(self.k_air), self.numerics.atol)

    # --- breakdown ---------------------------------------------------------
    def breakdown_kspace(self):
        """F split by in-plane wavevector kappa only, as many transfer-matrix
        tools do. No mode is located, so plasmons with an effective index below
        the emitter's count as "guided".

        air         into the substrate, kappa < k0 n_air (no glass-air interface)
        substrate   into the substrate, k0 n_air < kappa < k0 n_glass
        absorption  absorbed in the films, kappa < k_rad
        back        out through a transparent medium behind a finite metal
        guided      k_rad < kappa < k0 n_emitter
        evanescent  kappa > k0 n_emitter
        """
        F = self.total_power()
        supplied, glass, back, _ = self.radiative()
        cone = self.glass_cone()
        k_e = max(self.cav.ke, self.k_rad)
        guided = np.array([self.window(self.k_rad, k_e, ch) for ch in CHANNELS])
        evanescent = np.array([self.window(k_e, None, ch) for ch in CHANNELS])
        out = {"F": F, "glass": glass, "air": cone, "substrate": glass - cone,
               "absorption": supplied - glass - back, "guided": guided,
               "evanescent": evanescent, "back": back,
               "absorbed_radiative": supplied - glass - back}
        out["closure"] = float(np.max(np.abs(sum(out[k] for k in KSPACE_PARTS) / F - 1)))
        out["modes"] = []
        out["n_eff_te_end"] = out["n_eff_tm_end"] = k_e / self.cav.k0
        return out

    def boundaries(self, spp_index=None):
        """Upper kappa of the "waveguide" window for TE and TM, and the modes.

        TE has no plasmons: the window ends at the highest non-metal index.
        TM: the plasmons are the highest-index TM poles, one per metal facing the
        emitter; the window ends between them and the next TM pole.
        spp_index overrides the TM end with a given effective index.
        """
        p, k0 = self.cav.p, self.cav.k0
        sides = ([n for n, d in p.layers_plus if d > 0] + [p.n_plus],
                 [n for n, d in p.layers_minus if d > 0] + [p.n_minus])
        media = [self.cav.n_e, *sides[0], *sides[1]]
        n_max = max(np.real(n) for n in media if not is_metal(n))
        k_te = max(self.k_rad, n_max * k0)
        modes = mode_search.find_modes(self)
        n_plasmon = sum(any(is_metal(n) for n in side) for side in sides)
        if spp_index is not None:
            k_tm = max(self.k_rad, spp_index * k0)
        elif n_plasmon == 0:
            k_tm = k_te
        else:
            tm = sorted((m.n_eff.real for m in modes if m.pol == "TM"), reverse=True)
            if len(tm) <= n_plasmon:
                k_tm = self.k_rad                   # no TM waveguide mode
            else:                                   # valley below the plasmon(s)
                high, low = tm[n_plasmon - 1] * k0, tm[n_plasmon] * k0
                grid = np.linspace(low + 0.1 * (high - low), high - 0.1 * (high - low), 401)
                coef = self.cav.coefficients(grid)
                density = sum(self.cav.total_density(grid, coef, self.d, self.z,
                                                     channels=(ch,)).mean(axis=0)
                              for ch in CHANNELS if ch[0] == "TM")
                k_tm = float(grid[np.argmin(density)])
        return k_te, k_tm, modes

    def breakdown(self, spp_index=None):
        """F and where it goes. Each part is integrated on its own, so the
        difference between their sum and F ("closure") tests the numerics."""
        F = self.total_power()
        supplied, glass, back, air = self.radiative()
        k_te, k_tm, modes = self.boundaries(spp_index)
        waveguide, beyond = np.empty_like(F), np.empty_like(F)
        for c, channel in enumerate(CHANNELS):
            upper = k_te if channel[0] == "TE" else k_tm
            waveguide[c] = self.window(self.k_rad, upper, channel)
            beyond[c] = self.window(upper, None, channel)
        out = {"F": F, "glass": glass, "air": air, "substrate": glass - air,
               "waveguide": waveguide, "spp_abs": supplied - glass - back + beyond,
               "back": back, "absorbed_radiative": supplied - glass - back}
        out["closure"] = float(np.max(np.abs(sum(out[k] for k in PARTS) / F - 1)))
        out["modes"] = modes
        out["n_eff_te_end"] = k_te / self.cav.k0
        out["n_eff_tm_end"] = k_tm / self.cav.k0
        return out

    def angular_air(self, theta):
        """Power per steradian in air, (3, nz, ntheta); theta from the normal (rad)."""
        k_a = self.n_air * self.cav.k0
        kappa = k_a * np.sin(theta)
        inside = (kappa < self.k_air * (1 - 1e-12)) & (np.cos(theta) > 1e-9)
        out = np.zeros((len(CHANNELS), len(self.z), len(theta)))
        k = kappa[inside]
        out[:, :, inside] = (k_a ** 2 * np.cos(theta[inside]) / np.pi
                             * self.air_density(k, self.cav.coefficients(k)))
        return out


# --- averaging over emitter positions and spectrum ---------------------------
def emitter_positions(stk, average=None):
    if average:
        return (np.arange(average) + 0.5) / average
    return np.array([stk.data["emitter_position"]])


def evaluate(stk, positions=None, spectrum=None, numerics=None, recycling=True,
             spp_index=None, theta=None, detail=True, simplify=True, convention="modes"):
    """One result dict per wavelength. detail=False gives only F and air.

    convention "modes" (default) or "kspace" (Device.breakdown_kspace); in the
    k-space convention "air" is the power into the glass inside the escape cone.
    """
    if convention not in CONVENTIONS:
        raise StackError(f"convention must be one of {list(CONVENTIONS)}")
    numerics = numerics or Numerics()
    positions = emitter_positions(stk) if positions is None else positions
    spectrum = spectrum or [(stk.data["wavelength_nm"], 1.0)]
    results = []
    for wavelength, weight in spectrum:
        p, d_e, n_air = build_params(stk, wavelength, numerics, simplify)
        device = Device(p, d_e, positions, n_air, numerics, recycling)
        if detail and convention == "kspace":
            res = device.breakdown_kspace()
        elif detail:
            res = device.breakdown(spp_index)
        else:
            air = device.glass_cone() if convention == "kspace" else device.air_power()
            res = {"F": device.total_power(), "air": air}
        if theta is not None:
            res["angular"] = device.angular_air(theta)
        res.update(wavelength=wavelength, weight=weight)
        results.append(res)
    return results


def combine(results, f_h):
    """Fractions of F, orientation-weighted, then averaged.

    Each (wavelength, position) gives a fraction part / F (one photon per
    exciton); these are averaged uniformly over positions and with the spectral
    weights over wavelength. "F" is the correspondingly averaged total power and
    "eta_out" equals the "air" fraction. "glass", "air" and "angular" are also
    split into _TE and _TM (vertical dipoles contribute to TM only).
    """
    w = channel_weights(f_h)
    te = np.array([ch[0] == "TE" for ch in CHANNELS], float)
    out = {}
    for res in results:
        F = w @ res["F"]                                          # (nz,)
        for key in ("glass", "angular", *PARTS, *KSPACE_PARTS[2:5]):
            if key not in res:
                continue
            selections = {key: w}
            if key in ("glass", "air", "angular"):
                selections[key + "_TE"] = w * te
                selections[key + "_TM"] = w * (1 - te)
            for name, weights in selections.items():
                value = np.tensordot(weights, res[key], 1)        # (nz, ...)
                scaled = value / F.reshape(F.shape + (1,) * (value.ndim - 1))
                out[name] = out.get(name, 0) + res["weight"] * scaled.mean(axis=0)
        out["F"] = out.get("F", 0) + res["weight"] * F.mean()
    out["eta_out"] = out["air"]
    return out
