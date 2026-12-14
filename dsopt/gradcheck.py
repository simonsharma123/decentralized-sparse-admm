"""Automated finite-difference gradient checks."""
import numpy as np


def numerical_grad(f, w, h=1e-5):
    """Central-difference estimate of grad f at w (error O(h^2))."""
    g = np.zeros_like(w, dtype=float)
    for k in range(len(w)):
        e = np.zeros_like(w, dtype=float); e[k] = h
        g[k] = (f(w + e) - f(w - e)) / (2 * h)
    return g


def relative_error(a, b):
    """Scale-free distance ||a-b|| / (||a|| + ||b||)."""
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def check_gradient(f, grad_f, dim, n_points=5, tol=1e-6, scale=1.0, seed=0):
    """Compare grad_f with finite differences at random points.
    Returns (worst relative error, passed)."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_points):
        w = rng.normal(size=dim) * scale
        worst = max(worst, relative_error(grad_f(w), numerical_grad(f, w)))
    return worst, worst < tol
