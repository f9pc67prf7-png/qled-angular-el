"""Option 4: index trajectories from a time series of angular patterns.

One pattern is compatible with many sets of refractive indices: opposite changes in
the two layers next to the emitter nearly cancel. A separate best fit at every time
step can therefore jump between such sets. Here every state that agrees with the data
is kept, and dynamic programming picks one path through the whole record:

    1  PatternTable     the engine (sensitivity.compute) on a grid of indices
    2  candidate sets   C_i = {x : chi2_i(x) - min chi2_i <= quantile}
    3  best_path        min  sum_i chi2_i(x_i) + lam sum_i |(x_i+1 - x_i) / scale|^2 / dt_i
                        with x_i in C_i, |x_i+1 - x_i| <= max_rate dt_i and, if asked,
                        components that may only rise or only fall
       refine           the same search on finer and finer grids around that path
    4  invert           all steps, with lam from the discrepancy principle; the band holds
                        every value that the data and the hard constraints allow, without
                        the smoothness term

The measured quantity is the normalized pattern I(theta) / I(0).
"""
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from . import sensitivity as S

TINY = 1e-9


class InversionError(ValueError):
    """The record and the constraints do not fit together; the message says why."""


def chi2_quantile(p, dof):
    """Quantile of the chi-square distribution (exact for dof 1 and 2, else Wilson-Hilferty)."""
    if dof == 1:
        return NormalDist().inv_cdf((1 + p) / 2) ** 2
    if dof == 2:
        return float(-2 * np.log(1 - p))
    a = 2 / (9 * dof)
    return float(dof * (1 - a + NormalDist().inv_cdf(p) * np.sqrt(a)) ** 3)


# --- 1. forward model on a grid -----------------------------------------------------
def _evaluate(job):
    stack_data, changes, theta, kw = job
    base = S.Stack.from_mapping(stack_data)
    r = S.compute(S.with_indices(base, changes), theta=theta, **kw)
    return r["angular_norm"], r["metrics"]["eta_out_air"]


def run_engine(states, roles, theta, stack=None, workers=1, **kw):
    """Patterns (K, M) and eta_out (K,) of the engine at the given states (K, d)."""
    stack = stack or S.load_baseline()
    theta = np.asarray(theta, float)
    fine = np.union1d(theta, [0.0])                    # the engine normalizes to theta[0] = 0
    jobs = [(stack.data, dict(zip(roles, map(float, x))), fine, kw) for x in np.atleast_2d(states)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_evaluate, jobs))
    else:
        results = [_evaluate(j) for j in jobs]
    pick = np.searchsorted(fine, theta)
    return np.array([p[pick] for p, _ in results]), np.array([e for _, e in results])


class PatternTable:
    """The engine's pattern and eta_out as functions of a few real indices.

    axes: {role: (low, high)}, e.g. {"ETL": (1.50, 1.75), "HTL": (1.55, 1.80)}. The engine
    runs on Chebyshev nodes; in between, the polynomial through the nodes is used (its error
    is measured in validate_inversion.py).
    """

    def __init__(self, axes, theta, nodes, values):
        self.axes, self.theta, self.nodes, self.values = dict(axes), np.asarray(theta, float), nodes, values

    @classmethod
    def build(cls, axes, theta, nodes=9, stack=None, workers=1, **kw):
        j = np.arange(nodes)
        unit = np.cos(np.pi * j / (nodes - 1))[::-1]   # Chebyshev points, ends included
        grid = [lo + (hi - lo) * (unit + 1) / 2 for lo, hi in axes.values()]
        states = np.array(list(itertools.product(*grid)))
        pattern, eta = run_engine(states, list(axes), theta, stack, workers, **kw)
        values = np.column_stack([pattern, eta]).reshape(*(nodes,) * len(axes), -1)
        return cls(axes, theta, grid, values)

    def __call__(self, states):
        """(patterns (K, M), eta_out (K,)) at states (K, d)."""
        states = np.atleast_2d(np.asarray(states, float))
        out = None
        for x, nodes in zip(states.T, self.nodes):
            basis = _lagrange(x, nodes)                # (K, N)
            out = (np.tensordot(basis, self.values, 1) if out is None
                   else np.einsum("kn,kn...->k...", basis, out))
        return out[:, :-1], out[:, -1]

    def states(self, step):
        """All states on a regular grid of the given spacing, shape (K, d)."""
        axes = [np.linspace(lo, hi, int(round((hi - lo) / step)) + 1) for lo, hi in self.axes.values()]
        return np.array(list(itertools.product(*axes)))


def _lagrange(x, nodes):
    """Barycentric Lagrange basis at x for Chebyshev points of the second kind."""
    w = (-1.0) ** np.arange(len(nodes))
    w[[0, -1]] *= 0.5
    diff = x[:, None] - nodes[None, :]
    hit = np.abs(diff) < 1e-13
    terms = w / np.where(hit, 1.0, diff)
    basis = terms / terms.sum(axis=1, keepdims=True)
    exact = hit.any(axis=1)
    basis[exact] = hit[exact]
    return basis


# --- 2. states that agree with the data ---------------------------------------------
def misfit(patterns, data, noise):
    """chi2 (T, K) of K states against T measured patterns (T, M).

    patterns: (K, M), or (T, K, M) if every time has its own states.
    noise: one standard deviation, one per angle, or the (M, M) covariance matrix.
    """
    noise = np.asarray(noise, float)
    white = (np.linalg.inv(np.linalg.cholesky(noise)).T if noise.ndim == 2
             else np.diag(1 / np.broadcast_to(noise, data.shape[1])))
    patterns = itertools.repeat(patterns) if patterns.ndim == 2 else patterns
    return np.array([np.sum(((p - y) @ white) ** 2, axis=1) for p, y in zip(patterns, data)])


# --- 3. dynamic programming ------------------------------------------------------------
def _transition(left, right, dt, lam, scale, max_rate, direction):
    """Cost (K_left, K_right) of moving between two sets of states; inf where forbidden."""
    change = right[None, :, :] - left[:, None, :]
    cost = lam / dt * np.sum((change / scale) ** 2, axis=2)
    if max_rate is not None:
        cost[np.any(np.abs(change) > np.asarray(max_rate) * dt + TINY, axis=2)] = np.inf
    if direction is not None:
        cost[np.any(np.asarray(direction) * change < -TINY, axis=2)] = np.inf
    return cost


def best_path(times, states, cost, lam, scale=1.0, max_rate=None, direction=None, marginals=False):
    """Path of least total cost; states[i] is (K_i, d) and cost[i] (K_i,) at times[i].

    Bellman recursion: V_1(k) = cost_1(k), V_i(k) = cost_i(k) + min_j [V_i-1(j) + move(j, k)].
    Returns the index of the chosen state at every time and the total cost; marginals=True
    adds, for every state, the cost of the best path through it.
    """
    dt = np.diff(times)
    move = lambda i: _transition(states[i], states[i + 1], dt[i], lam, scale, max_rate, direction)
    value, origin = [cost[0]], []
    for i in range(len(dt)):
        arrive = value[i][:, None] + move(i)
        origin.append(arrive.argmin(axis=0))
        value.append(arrive.min(axis=0) + cost[i + 1])
    total = float(value[-1].min())
    if not np.isfinite(total):
        raise InversionError("no trajectory satisfies the constraints: allow a larger max_rate, a "
                             "higher confidence, or check the assumed direction of change")
    path = [int(value[-1].argmin())]
    for back in reversed(origin):
        path.append(int(back[path[-1]]))
    path = np.array(path[::-1])
    if not marginals:
        return path, total
    after, through = np.zeros(len(cost[-1])), [value[-1]]
    for i in range(len(dt) - 1, -1, -1):
        after = (move(i) + (after + cost[i + 1])[None, :]).min(axis=1)
        through.append(value[i] + after)
    return path, total, through[::-1]


def refine(times, path, cost_at, step, finest, low, high, lam, *rules):
    """Repeat the search on a grid of half the spacing around the path, down to `finest`.

    cost_at maps states (T, K, d) to their costs (T, K). Without this step the grid makes a
    slow change look like a few jumps, which the smoothness term punishes too much.
    """
    offsets = np.array(list(itertools.product((-1, 0, 1), repeat=path.shape[1])), float)
    rows = np.arange(len(times))
    while step > finest:
        step /= 2
        for _ in range(50):
            near = np.clip(path[:, None] + step * offsets, low, high)
            new = near[rows, best_path(times, near, cost_at(near), lam, *rules)[0]]
            if np.allclose(new, path, atol=TINY):
                break
            path = new
    return path


# --- 4. the complete inversion ------------------------------------------------------------
@dataclass
class Result:
    times: np.ndarray
    roles: list
    path: np.ndarray            # (T, d) selected trajectory
    low: np.ndarray             # (T, d) band: values on any admissible path that fits as well
    high: np.ndarray
    independent: np.ndarray     # (T, d) best fit of every step on its own, for comparison
    eta_path: np.ndarray        # eta_out along the selected trajectory
    chi2_path: np.ndarray       # misfit of the selected trajectory per step
    chi2_min: np.ndarray        # smallest misfit per step
    fit_ok: np.ndarray          # False: not even the best state describes this step
    n_candidates: np.ndarray
    lam: float


def invert(times, data, table, noise, step=0.005, finest=2e-4, start=None, confidence=0.999,
           scale=1.0, max_rate=None, direction=None, lam=None, delta=3.84):
    """Select one index trajectory for a record of normalized patterns.

    times      (T,), increasing, any unit
    data       (T, M), I(theta) / I(0) at table.theta
    noise      see misfit
    step       spacing of the first state grid; `finest` is that of the last one
    start      (state, tolerance): the pristine indices and how well they are known
    max_rate   largest |dx/dt| per component (None: unlimited)
    direction  +1, -1 or 0 per component: only rising, only falling, free
    lam        smoothing weight; None: the largest one for which the path's mean excess misfit
               over the independent fits stays within the number of unknowns d, the value
               expected for the true path
    delta      the band holds the values of all admissible paths whose total misfit is within
               delta of the smallest one (3.84: 95 % for one index, linear Gaussian case)
    """
    times, data = np.asarray(times, float), np.atleast_2d(np.asarray(data, float))
    if len(times) != len(data) or np.any(np.diff(times) <= 0):
        raise InversionError("times must be increasing, with one pattern per time")
    if data.shape[1] != len(table.theta):
        raise InversionError("the data and the table have different angles")
    if max_rate is not None and np.min(max_rate) * np.min(np.diff(times)) < step:
        raise InversionError("max_rate allows less than one grid step between two times: average "
                             "the record in time or use a smaller step")
    grid = table.states(step)
    d, low, high = grid.shape[1], *np.array(list(table.axes.values())).T
    use = table.theta > 0                              # I(0) / I(0) = 1 carries nothing
    noise = np.asarray(noise, float)
    noise = noise[np.ix_(use, use)] if noise.ndim == 2 else noise[use] if noise.ndim else noise
    chi2 = misfit(table(grid)[0][:, use], data[:, use], noise)
    best, limit = chi2.min(axis=1), chi2_quantile(confidence, d)

    def near_start(x):
        return np.all(np.abs(x - start[0]) <= start[1] + TINY, axis=-1) if start is not None else True

    def cost_at(x):
        pattern = table(x.reshape(-1, d))[0][:, use].reshape(*x.shape[:2], -1)
        cost = misfit(pattern, data[:, use], noise)
        cost[cost - best[:, None] > limit] = np.inf
        cost[0][~(near_start(x[0]) & np.ones(x.shape[1], bool))] = np.inf
        return cost

    keep = chi2 - best[:, None] <= limit               # the candidate sets C_i
    keep[0] &= near_start(grid)
    if not keep[0].any():
        raise InversionError("the first pattern disagrees with the given pristine indices")
    states, cost = [grid[k] for k in keep], [c[k] for c, k in zip(chi2, keep)]
    rules = scale, max_rate, direction

    def solve(weight):
        k = best_path(times, states, cost, weight, *rules)[0]
        path = np.array([s[j] for s, j in zip(states, k)])
        path = refine(times, path, cost_at, step, finest, low, high, weight, *rules)
        return path, cost_at(path[:, None])[:, 0]

    if lam is None:
        unit = np.median(np.diff(times)) / step ** 2   # lam at which one grid step costs 1
        small, large = -4.0, 8.0                       # decades around it
        if np.mean(solve(unit * 10 ** large)[1] - best) <= d:
            small = large                              # the record shows no change at all
        while large - small > 0.05:
            middle = (small + large) / 2
            fits = np.mean(solve(unit * 10 ** middle)[1] - best) <= d
            small, large = (middle, large) if fits else (small, middle)
        lam = unit * 10 ** small
    path, chi2_path = solve(lam)
    _, total, through = best_path(times, states, cost, 0.0, *rules, marginals=True)
    inside = [s[c <= total + delta] for s, c in zip(states, through)]
    return Result(times, list(table.axes), path,
                  np.array([x.min(axis=0) for x in inside]) - step / 2,
                  np.array([x.max(axis=0) for x in inside]) + step / 2,
                  grid[chi2.argmin(axis=1)], table(path)[1], chi2_path, best,
                  best <= chi2_quantile(0.999, int(use.sum()) - d), keep.sum(axis=1), float(lam))
