"""Decentralized training across nodes that never share data rows.

* prox_dgd   - baseline: average with ring neighbours, then a local
               proximal-gradient step. Simple, but with a fixed step it only reaches
               a neighbourhood of the optimum on non-IID data.
* run_dadmm  - decentralized consensus ADMM (Shi et al., 2014).
               One thread per node, messages only to ring neighbours, local
               subproblem solved by warm-started FISTA. Converges to the exact
               centralized optimum.
"""
import queue
import threading
import time
import numpy as np
from .objectives import soft_threshold, penalty_mask


def ring(n):
    """Neighbour lists of a ring (n=2 gives a single edge)."""
    return {i: sorted({(i - 1) % n, (i + 1) % n} - {i}) for i in range(n)}


def ring_mixing_matrix(n):
    """Doubly-stochastic Metropolis weights on a ring."""
    nb = ring(n); W = np.zeros((n, n))
    for i in range(n):
        for j in nb[i]:
            W[i, j] = 1.0 / (1 + max(len(nb[i]), len(nb[j])))
        W[i, i] = 1.0 - W[i].sum()
    return W


def prox_dgd(nodes, lam1, lam2, iters=300, step=None, monitor=None):
    """x_i <- prox( sum_j W_ij x_j - a * grad f_i(x_i) ).  Returns the mean model and history."""
    M, d = len(nodes), nodes[0].G.shape[0]
    mask, W = penalty_mask(d), ring_mixing_matrix(M)
    if step is None:
        step = 1.0 / max(np.linalg.eigvalsh(n.G).max() + lam2 / M for n in nodes)
    X = np.zeros((M, d))
    hist = {"obj": [], "consensus": [], "time": []}; t0 = time.perf_counter()
    for _ in range(iters):
        G = np.stack([n.G @ X[i] - n.h + (lam2 / M) * mask * X[i] for i, n in enumerate(nodes)])
        X = soft_threshold(W @ X - step * G, step * lam1 / M, mask)
        xbar = X.mean(0)
        hist["consensus"].append(np.max(np.linalg.norm(X - xbar, axis=1)))
        hist["time"].append(time.perf_counter() - t0)
        if monitor: hist["obj"].append(monitor(xbar))
    return X.mean(0), hist


class Node(threading.Thread):
    """One server. Private statistics stay inside the thread; only model vectors move.

        x_i <- argmin f_i(x) + a_i.x + c * sum_j ||x - (x_i + x_j)/2||^2   (local FISTA)
        a_i <- a_i + c * sum_j (x_i - x_j)
    """

    def __init__(self, i, data, lam1, lam2, n_nodes, inbox, outboxes, iters, c, log, inner=30):
        super().__init__(daemon=True)
        self.i, self.inbox, self.outboxes, self.iters, self.c, self.log = i, inbox, outboxes, iters, c, log
        self.G, self.h = data.G, data.h
        self.lam1, self.lam2, self.M, self.inner = lam1, lam2, n_nodes, inner
        self.d = self.G.shape[0]
        self.mask = penalty_mask(self.d)
        self.deg = len(outboxes)
        self.Lip = np.linalg.eigvalsh(self.G).max() + lam2 / n_nodes + 2 * c * self.deg
        self.bytes_sent, self.messages = 0, 0

    def local_step(self, x0, alpha, nbr_mid):
        c, M = self.c, self.M
        x = y = x0.copy(); t = 1.0
        for _ in range(self.inner):
            g = (self.G @ y - self.h + (self.lam2 / M) * self.mask * y + alpha
                 + 2 * c * (self.deg * y - nbr_mid))
            x_new = soft_threshold(y - g / self.Lip, self.lam1 / (M * self.Lip), self.mask)
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = x_new + (t - 1) / t_new * (x_new - x); x, t = x_new, t_new
        return x

    def exchange(self, x):
        """Send x to each neighbour, then block until each neighbour's x arrives."""
        for q in self.outboxes.values():
            q.put(x.copy()); self.bytes_sent += x.nbytes; self.messages += 1
        return {j: self.inbox[j].get(timeout=60) for j in self.outboxes}

    def run(self):
        x, alpha = np.zeros(self.d), np.zeros(self.d)
        nbr = self.exchange(x)
        for k in range(self.iters):
            nbr_mid = sum((x + xj) / 2 for xj in nbr.values())
            x = self.local_step(x, alpha, nbr_mid)
            nbr = self.exchange(x)
            alpha = alpha + self.c * sum(x - xj for xj in nbr.values())
            self.log[k] = x                        # monitoring only (a model, never data)


def run_dadmm(nodes, lam1, lam2, iters=300, c=0.1, inner=30):
    """Launch one thread per node on a ring. Returns per-iteration models of all nodes
    (iters x nodes x d), wall-clock runtime and communication volume."""
    n, d = len(nodes), nodes[0].G.shape[0]
    nb = ring(n)
    boxes = {(i, j): queue.Queue() for i in nb for j in nb[i]}          # directed edge i -> j
    logs = [np.zeros((iters, d)) for _ in range(n)]
    threads = [Node(i, nodes[i], lam1, lam2, n,
                    inbox={j: boxes[(j, i)] for j in nb[i]},
                    outboxes={j: boxes[(i, j)] for j in nb[i]},
                    iters=iters, c=c, log=logs[i], inner=inner) for i in range(n)]
    t0 = time.perf_counter()
    for th in threads: th.start()
    for th in threads: th.join()
    runtime = time.perf_counter() - t0
    return dict(X=np.stack(logs, 1), runtime=runtime,
                bytes=sum(th.bytes_sent for th in threads),
                messages=sum(th.messages for th in threads),
                edges=sum(len(v) for v in nb.values()), iters=iters)


def consensus_error(X):
    """max_i ||x_i - mean|| for each iteration of an (iters x nodes x d) log."""
    return np.max(np.linalg.norm(X - X.mean(1, keepdims=True), axis=2), axis=1)
