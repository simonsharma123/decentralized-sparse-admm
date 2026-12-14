"""Sparse elastic-net regression objective, split across nodes.

    F(x) = 1/(2N) * sum_i ||A_i x - b_i||^2 + lam1 * ||x||_1 + lam2/2 * ||x||^2

The intercept (x[0]) is never penalised. Node i owns the local part

    f_i(x) = 1/(2N) ||A_i x - b_i||^2 + (1/M) (lam1 ||x||_1 + lam2/2 ||x||^2),

so that sum_i f_i = F. The smooth part is handled by gradients, the L1 part by
its proximal operator (soft-thresholding).
"""
import numpy as np


def penalty_mask(d):
    """1 for penalised weights, 0 for the intercept."""
    return np.r_[0.0, np.ones(d - 1)]


def soft_threshold(v, t, mask=None):
    """Proximal operator of t*||.||_1 (L1 shrinkage). Coordinates with mask=0 are untouched."""
    shrunk = np.sign(v) * np.maximum(np.abs(v) - t, 0.0)
    return shrunk if mask is None else np.where(mask > 0, shrunk, v)


class LocalData:
    """Sufficient statistics of one node: G = A^T A / N, h = A^T b / N, c = b^T b / N.
    The raw rows stay inside the node; only these are used for training."""

    def __init__(self, A, b, n_total):
        self.A, self.b, self.N = A, b, n_total
        self.G = A.T @ A / n_total
        self.h = A.T @ b / n_total
        self.c = b @ b / n_total

    def smooth_loss(self, x):
        return 0.5 * (x @ self.G @ x) - self.h @ x + 0.5 * self.c

    def smooth_grad(self, x):
        return self.G @ x - self.h


class ElasticNet:
    """Global objective built from node statistics (used for monitoring and baselines)."""

    def __init__(self, nodes, lam1, lam2):
        self.nodes, self.lam1, self.lam2 = nodes, lam1, lam2
        self.d = nodes[0].G.shape[0]
        self.mask = penalty_mask(self.d)
        self.G = sum(n.G for n in nodes)
        self.h = sum(n.h for n in nodes)
        self.c = sum(n.c for n in nodes)

    def smooth(self, x):
        """Least-squares part plus the L2 term (differentiable)."""
        xm = x * self.mask
        return 0.5 * (x @ self.G @ x) - self.h @ x + 0.5 * self.c + 0.5 * self.lam2 * xm @ xm

    def smooth_grad(self, x):
        return self.G @ x - self.h + self.lam2 * self.mask * x

    def value(self, x):
        return self.smooth(x) + self.lam1 * np.sum(np.abs(x * self.mask))

    def lipschitz(self):
        """L = lambda_max of the smooth Hessian; mu = lambda_min (strong convexity)."""
        ev = np.linalg.eigvalsh(self.G + self.lam2 * np.diag(self.mask))
        return ev.max(), ev.min()


# ---- Gradient backends: the same gradient as loops, NumPy and cached statistics ----
def lsq_grad_loops(x, A, b, n_total):
    """Gradient of 1/(2N)||Ax-b||^2 with plain Python loops (slow, easy to verify)."""
    n, d = A.shape
    g = [0.0] * d
    for i in range(n):
        r = sum(A[i, j] * x[j] for j in range(d)) - b[i]
        for j in range(d):
            g[j] += A[i, j] * r / n_total
    return np.array(g)


def lsq_grad_numpy(x, A, b, n_total):
    """Vectorised gradient of 1/(2N)||Ax-b||^2."""
    return A.T @ (A @ x - b) / n_total


def lsq_grad_gram(x, G, h):
    """Gradient from cached sufficient statistics: O(d^2) per call, independent of n."""
    return G @ x - h
