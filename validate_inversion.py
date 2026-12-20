"""Checks of option 4, microcavity/inversion.py (about 1 minute).

    python validate_inversion.py
"""
import itertools

import numpy as np

from microcavity import inversion as V

FAILED = []


def check(name, error, tol):
    ok = bool(np.isfinite(error) and error <= tol)
    print(f"  {name:66s} {error:8.1e}  (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")
    if not ok:
        FAILED.append(name)


def expect(name, ok):
    print(f"  {name:66s} {'ok' if ok else 'FAIL'}")
    if not ok:
        FAILED.append(name)


def quantiles():
    print("\n1. chi-square quantiles against tabulated values")
    table = {(0.95, 1): 3.841, (0.95, 2): 5.991, (0.999, 2): 13.816, (0.95, 12): 21.026,
             (0.999, 12): 32.909, (0.95, 14): 23.685, (0.999, 40): 73.402}
    check("largest relative error", max(abs(V.chi2_quantile(*k) / v - 1) for k, v in table.items()), 5e-3)


def brute_force(times, states, cost, lam, scale, max_rate=None, direction=None):
    """Cost of the best path, and of the best path through each state, by trying all paths."""
    best, through = np.inf, [np.full(len(c), np.inf) for c in cost]
    for chosen in itertools.product(*(range(len(c)) for c in cost)):
        total = sum(c[k] for c, k in zip(cost, chosen))
        for i in range(len(times) - 1):
            change, dt = states[i + 1][chosen[i + 1]] - states[i][chosen[i]], times[i + 1] - times[i]
            total += lam / dt * np.sum((change / scale) ** 2)
            if max_rate is not None and np.any(np.abs(change) > np.array(max_rate) * dt + 1e-9):
                total = np.inf
            if direction is not None and np.any(np.array(direction) * change < -1e-9):
                total = np.inf
        best = min(best, total)
        for i, k in enumerate(chosen):
            through[i][k] = min(through[i][k], total)
    return best, through


def dynamic_programming():
    print("\n2. dynamic programming against all possible paths (random small problems)")
    rng = np.random.default_rng(0)
    worst = {"free": 0.0, "rate bound": 0.0, "one-way change": 0.0}
    worst_marginal, solved, infeasible = 0.0, 0, []
    for _ in range(60):
        times = np.cumsum(rng.uniform(0.5, 1.5, 5))
        states = [rng.uniform(0, 1, (rng.integers(3, 6), 2)) for _ in times]
        cost = [rng.exponential(3, len(s)) for s in states]
        lam, scale = 10 ** rng.uniform(-2, 2), rng.uniform(0.5, 2, 2)
        for name, kw in (("free", {}), ("rate bound", {"max_rate": [0.6, 0.6]}),
                         ("one-way change", {"direction": [1, 0]})):
            best, through = brute_force(times, states, cost, lam, scale, **kw)
            try:
                _, total, marginal = V.best_path(times, states, cost, lam, scale, marginals=True, **kw)
            except V.InversionError:
                infeasible.append(not np.isfinite(best))
                continue
            solved += 1
            worst[name] = max(worst[name], abs(total - best) / best)
            for a, b in zip(marginal, through):
                finite = np.isfinite(b)
                worst_marginal = max(worst_marginal, 0.0 if np.array_equal(finite, np.isfinite(a)) else np.inf,
                                     float(np.max(np.abs(a[finite] - b[finite]), initial=0)))
    for name, error in worst.items():
        check(f"least cost, {name}", error, 1e-12)
    check(f"cost of the best path through every state ({solved} problems)", worst_marginal, 1e-10)
    expect(f"refused only where no path exists ({len(infeasible)} problems)", all(infeasible))


def refinement():
    print("\n3. refinement against the exact solution of a linear problem")
    rng = np.random.default_rng(3)
    times, lam, noise = np.linspace(0, 1, 30), 40.0, 0.02
    data = 0.1 * times + noise * rng.standard_normal(30)
    cost_at = lambda x: ((x[..., 0] - data[:, None]) / noise) ** 2
    grid = np.linspace(-0.2, 0.4, 61)[:, None]         # spacing 0.01
    k, _ = V.best_path(times, [grid] * 30, cost_at(np.broadcast_to(grid, (30, 61, 1))), lam)
    path = V.refine(times, grid[k], cost_at, 0.01, 1e-5, -0.2, 0.4, lam)
    D = np.diff(np.eye(30), axis=0)                    # the normal equations of the same cost
    exact = np.linalg.solve(np.eye(30) / noise ** 2 + lam * D.T @ D / (times[1] - times[0]), data / noise ** 2)
    check("largest difference from the exact smooth path", np.abs(path[:, 0] - exact).max(), 5e-5)


def forward_table(workers):
    print("\n4. interpolated table against the engine")
    theta = np.arange(0, 71, 5.0)
    table = V.PatternTable.build({"ETL": (1.50, 1.75), "HTL": (1.55, 1.80)}, theta, workers=workers)
    rng = np.random.default_rng(1)
    states = np.column_stack([rng.uniform(1.50, 1.75, 12), rng.uniform(1.55, 1.80, 12)])
    pattern, eta = V.run_engine(states, ["ETL", "HTL"], theta, workers=workers)
    p, e = table(states)
    check("pattern at 12 random states (fraction of the forward intensity)", np.abs(p - pattern).max(), 1e-5)
    check("eta_out at the same states", np.abs(e - eta).max(), 1e-5)
    return table


def records(table):
    print("\n5. synthetic records with a known answer")
    t = np.linspace(0, 1, 25)
    truth = np.column_stack([1.60 + 0.02 * t, 1.70 - 0.03 * (1 - np.exp(-t / 0.4))])
    clean, _ = table(truth)
    start = ([1.60, 1.70], 0.005)
    r = V.invert(t, clean, table, 1e-4, step=0.0025, finest=2e-5, lam=1e-3, start=start)
    check("noise-free record: largest distance from the truth", np.abs(r.path - truth).max(), 2e-3)
    rng = np.random.default_rng(2)
    noisy = clean + 0.005 * rng.standard_normal(clean.shape) * (table.theta > 0)
    r = V.invert(t, noisy, table, 0.005, start=start, max_rate=[0.25, 0.25])
    limit = 0.25 * np.diff(t)[:, None]
    expect("rate bound and pristine start are respected",
           bool(np.all(np.abs(np.diff(r.path, axis=0)) <= limit + 1e-8)
                and np.all(np.abs(r.path[0] - start[0]) <= 0.005 + 1e-8)))
    expect("mean excess misfit does not exceed the number of unknowns", np.mean(r.chi2_path - r.chi2_min) <= 2)
    inside = []
    for seed in range(20):
        noise = 0.005 * np.random.default_rng(100 + seed).standard_normal(clean.shape) * (table.theta > 0)
        b = V.invert(t, clean + noise, table, 0.005, start=start, max_rate=[0.25, 0.25], lam=r.lam)
        inside.append((truth >= b.low) & (truth <= b.high))
    expect(f"the band holds the truth in at least 95 % of all cases ({100 * np.mean(inside):.1f} %)", np.mean(inside) >= 0.95)
    expect("rms error at least 3 times smaller than with independent fits",
           bool(np.sqrt(np.mean((r.path - truth) ** 2)) * 3 < np.sqrt(np.mean((r.independent - truth) ** 2))))
    one_way = V.invert(t, noisy, table, 0.005, direction=[1, -1])
    expect("one-way change: the ETL index never falls, the HTL index never rises",
           bool(np.all(np.diff(one_way.path[:, 0]) >= -1e-8) and np.all(np.diff(one_way.path[:, 1]) <= 1e-8)))
    for name, kw in (("a wrong pristine state", dict(start=([1.75, 1.80], 0.005))),
                     ("a rate bound finer than the grid", dict(max_rate=[0.05, 0.05]))):
        try:
            V.invert(t, noisy, table, 0.005, **kw)
            expect(f"refused: {name}", False)
        except V.InversionError:
            expect(f"refused: {name}", True)


if __name__ == "__main__":
    quantiles()
    dynamic_programming()
    refinement()
    records(forward_table(workers=4))
    print("\nFailed:", FAILED or "none")
    raise SystemExit(1 if FAILED else 0)
