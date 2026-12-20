"""Adaptive Gauss-Legendre integration on real kappa for vector integrands."""
import warnings

import numpy as np


def integrate(f, edges, atol=1e-7, order=12, start_panels=8, max_depth=24):
    """Integral of f over dkappa^2 from edges[0] to edges[-1].

    f(kappa) returns an array (..., len(kappa)); the result has shape (...).
    Every edge may be a square-root branch point (a light line), so each
    segment is mapped with kappa = a + (b - a)(1 - cos(pi u)) / 2. Panels in u
    are halved until the result changes by less than atol per unit of u.
    """
    edges = np.asarray(edges, float)
    a, b = edges[:-1], edges[1:]
    keep = b - a > 1e-12 * max(edges[-1], 1e-300)
    a, b = a[keep], b[keep]
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2

    def quad(seg, u0, width):
        u = u0[:, None] + width[:, None] * x
        span = (b[seg] - a[seg])[:, None]
        kappa = a[seg][:, None] + span * (1 - np.cos(np.pi * u)) / 2
        jac = span * np.pi * np.sin(np.pi * u) / 2 * 2 * kappa * width[:, None] * w
        values = np.asarray(f(kappa.ravel()))
        values = values.reshape(values.shape[:-1] + kappa.shape)
        return (values * jac).sum(axis=-1)                  # (..., panels)

    seg = np.repeat(np.arange(len(a)), start_panels)
    u0 = np.tile(np.arange(start_panels) / start_panels, len(a))
    width = np.full(seg.shape, 1 / start_panels)
    coarse = quad(seg, u0, width)
    total = np.zeros(coarse.shape[:-1])
    for depth in range(max_depth):
        half = width / 2
        n = len(seg)
        both = quad(np.concatenate([seg, seg]), np.concatenate([u0, u0 + half]),
                    np.concatenate([half, half]))
        left, right = both[..., :n], both[..., n:]
        fine = left + right
        error = np.abs(fine - coarse).reshape(-1, n).max(axis=0)
        done = (error <= atol * width) | (error <= 1e-13)
        if depth == max_depth - 1 and not done.all():
            warnings.warn(f"radiative integral: {int((~done).sum())} panels not converged")
            done[:] = True
        total = total + fine[..., done].sum(axis=-1)
        more = ~done
        if not more.any():
            break
        seg = np.concatenate([seg[more], seg[more]])
        u0 = np.concatenate([u0[more], u0[more] + half[more]])
        width = np.concatenate([half[more], half[more]])
        coarse = np.concatenate([left[..., more], right[..., more]], axis=-1)
    return total
