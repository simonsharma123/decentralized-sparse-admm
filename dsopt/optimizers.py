"""Centralized solvers for the elastic-net objective (reference baselines).

* genetic_algorithm   - gradient-free search over whole weight vectors
* proximal_gd         - gradient step with alpha = 1/L, then L1 prox (ISTA)
* fista               - accelerated proximal gradient with adaptive restart
"""
import time
import numpy as np
from .objectives import soft_threshold


def _record(hist, prob, x, t0):
    hist["obj"].append(prob.value(x)); hist["time"].append(time.perf_counter() - t0)


def proximal_gd(prob, iters=500, x0=None):
    """x <- prox_{lam1/L}(x - grad/L). With alpha = 1/L the objective never increases
    (descent lemma) and on a strongly convex problem the error shrinks by
    at most (1 - mu/L) per step."""
    L, _ = prob.lipschitz()
    x = np.zeros(prob.d) if x0 is None else x0.copy()
    hist = {"obj": [], "time": []}; t0 = time.perf_counter()
    for _ in range(iters):
        x = soft_threshold(x - prob.smooth_grad(x) / L, prob.lam1 / L, prob.mask)
        _record(hist, prob, x, t0)
    return x, hist


def fista(prob, iters=500, x0=None, restart=True):
    """Accelerated proximal gradient (Beck & Teboulle) with function-value restart."""
    L, _ = prob.lipschitz()
    x = np.zeros(prob.d) if x0 is None else x0.copy()
    y, t, f_prev = x.copy(), 1.0, np.inf
    hist = {"obj": [], "time": []}; t0 = time.perf_counter()
    for _ in range(iters):
        x_new = soft_threshold(y - prob.smooth_grad(y) / L, prob.lam1 / L, prob.mask)
        f_new = prob.value(x_new)
        if restart and f_new > f_prev:            # momentum overshot: restart from x
            t, y = 1.0, x.copy()
            hist["obj"].append(f_prev); hist["time"].append(time.perf_counter() - t0)
            continue
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = x_new + (t - 1) / t_new * (x_new - x)
        x, t, f_prev = x_new, t_new, f_new
        hist["obj"].append(f_new); hist["time"].append(time.perf_counter() - t0)
    return x, hist


def genetic_algorithm(prob, pop_size=60, gens=300, k=3, p_cross=0.8, alpha=0.5,
                      p_mut=0.05, sigma=0.1, elite=2, seed=0):
    """Real-coded GA: tournament selection, BLX-alpha crossover,
    Gaussian mutation with decaying sigma, elitism. Fitness = -F(x)."""
    rng = np.random.default_rng(seed)
    pop = rng.normal(0, 0.1, (pop_size, prob.d))
    pop[:, 0] += prob.h[0] / prob.G[0, 0]          # start the intercept at mean log(price)
    hist = {"obj": [], "time": []}; t0 = time.perf_counter()
    for _ in range(gens):
        fit = -np.array([prob.value(ind) for ind in pop])
        order = np.argsort(-fit)
        hist["obj"].append(-fit[order[0]]); hist["time"].append(time.perf_counter() - t0)
        children = [pop[i].copy() for i in order[:elite]]
        while len(children) < pop_size:
            p1, p2 = (pop[max(rng.choice(pop_size, k), key=lambda i: fit[i])] for _ in range(2))
            if rng.random() < p_cross:
                lo, hi = np.minimum(p1, p2), np.maximum(p1, p2); d = hi - lo
                child = rng.uniform(lo - alpha * d, hi + alpha * d)
            else:
                child = p1.copy()
            m = rng.random(prob.d) < p_mut
            child[m] += rng.normal(0, sigma, m.sum())
            children.append(child)
        pop = np.array(children); sigma *= 0.99
    fit = np.array([prob.value(ind) for ind in pop])
    return pop[int(np.argmin(fit))], hist
