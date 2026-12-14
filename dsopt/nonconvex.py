"""Multi-layer weights in one flat vector, and saddle-point escape.

A tanh MLP has an exact saddle at theta = 0 (every hidden unit outputs 0, so every
weight gradient is 0). Plain GD and Adam cannot move there; PerturbedAdam adds a small
random kick when progress stalls and then uses adaptive steps to leave the flat region.
"""
import time
import numpy as np


class ParamVector:
    """Layer tensors (W1, b1, W2, b2, ...) <-> one flat vector theta, with shape checks."""

    def __init__(self, shapes):
        self.shapes = [tuple(s) for s in shapes]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.dim = int(self.offsets[-1])

    def unflatten(self, theta):
        if theta.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {theta.shape}")
        return [theta[a:b].reshape(s) for a, b, s in
                zip(self.offsets[:-1], self.offsets[1:], self.shapes)]

    def flatten(self, tensors):
        for t, s in zip(tensors, self.shapes):
            if t.shape != s:
                raise ValueError(f"shape mismatch: {t.shape} vs {s}")
        return np.concatenate([t.ravel() for t in tensors])


class MLP:
    """tanh hidden layers, linear output, loss = 0.5 * mean squared error."""

    def __init__(self, sizes):
        self.sizes = list(sizes)
        shapes = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            shapes += [(a, b), (b,)]
        self.pv = ParamVector(shapes)
        self.L = len(sizes) - 1

    def init(self, scheme="xavier", seed=0):
        rng = np.random.default_rng(seed); ts = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            W = rng.normal(0, np.sqrt(2 / (a + b)), (a, b)) if scheme == "xavier" else np.zeros((a, b))
            ts += [W, np.zeros(b)]
        return self.pv.flatten(ts)

    def _forward(self, theta, X):
        P = self.pv.unflatten(theta); acts = [X]; h = X
        for l in range(self.L):
            h = h @ P[2 * l] + P[2 * l + 1]
            if l < self.L - 1:
                h = np.tanh(h)
            acts.append(h)
        return P, acts

    def predict(self, theta, X):
        return self._forward(theta, X)[1][-1].ravel()

    def loss_grad(self, theta, X, y):
        P, acts = self._forward(theta, X)
        r = acts[-1].ravel() - y
        delta = (r / len(y))[:, None]; grads = [None] * (2 * self.L)
        for l in reversed(range(self.L)):
            grads[2 * l] = acts[l].T @ delta
            grads[2 * l + 1] = delta.sum(0)
            if l > 0:
                delta = (delta @ P[2 * l].T) * (1 - acts[l] ** 2)
        return 0.5 * np.mean(r ** 2), self.pv.flatten(grads)


class GD:
    name = "GD"
    def __init__(self, eta): self.eta = eta
    def reset(self, d): pass
    def step(self, th, g, t): return th - self.eta * g, False


class Adam:
    name = "Adam"
    def __init__(self, eta, b1=0.9, b2=0.999, eps=1e-8):
        self.eta, self.b1, self.b2, self.eps = eta, b1, b2, eps
    def reset(self, d): self.m, self.v = np.zeros(d), np.zeros(d)
    def step(self, th, g, t):
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh, vh = self.m / (1 - self.b1 ** (t + 1)), self.v / (1 - self.b2 ** (t + 1))
        return th - self.eta * mh / (np.sqrt(vh) + self.eps), False


class PerturbedAdam(Adam):
    """Adam plus a uniform-ball kick when ||g|| <= g_thresh (at most every t_thresh steps)."""
    name = "PerturbedAdam"
    def __init__(self, eta, g_thresh=1e-4, radius=0.1, t_thresh=50, seed=0):
        super().__init__(eta)
        self.g_thresh, self.radius, self.t_thresh, self.seed = g_thresh, radius, t_thresh, seed
    def reset(self, d):
        super().reset(d); self.rng = np.random.default_rng(self.seed); self.t_last = -10 ** 9
    def step(self, th, g, t):
        kicked = False
        if np.linalg.norm(g) <= self.g_thresh and t - self.t_last > self.t_thresh:
            u = self.rng.normal(size=th.size); u /= np.linalg.norm(u)
            th = th + self.radius * self.rng.uniform() ** (1 / th.size) * u
            self.t_last, kicked = t, True
        new, _ = super().step(th, g, t)
        return new, kicked


def train(objective, theta0, opt, iters):
    """Core loop: loss/grad -> log -> optimizer step. Returns theta and history."""
    th = theta0.astype(float).copy(); opt.reset(th.size)
    hist = {"loss": [], "gnorm": [], "kicks": 0, "time": 0.0}; t0 = time.perf_counter()
    for t in range(iters):
        loss, g = objective(th)
        hist["loss"].append(float(loss)); hist["gnorm"].append(float(np.linalg.norm(g)))
        th, kicked = opt.step(th, g, t); hist["kicks"] += kicked
    hist["time"] = time.perf_counter() - t0
    return th, hist


def saddle_quartic(theta):
    """f(x,y) = x^2/2 + y^4/4 - y^2/2: strict saddle at 0, minima at (0, +-1)."""
    x, y = theta
    return 0.5 * x ** 2 + 0.25 * y ** 4 - 0.5 * y ** 2, np.array([x, y ** 3 - y])
