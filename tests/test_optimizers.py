import numpy as np
from dsopt import soft_threshold, proximal_gd, fista, genetic_algorithm, LocalData, ElasticNet


def test_soft_threshold_values_and_intercept():
    v = np.array([-0.5, -0.05, 0.0, 0.03, 0.4])
    assert np.allclose(soft_threshold(v, 0.1), [-0.4, 0, 0, 0, 0.3])
    mask = np.array([0.0, 1, 1, 1, 1])
    assert soft_threshold(v, 0.1, mask)[0] == -0.5          # intercept untouched


def test_gd_with_1_over_L_solves_quadratic():
    """Quadratic test: f = 0.5 x'Ax - b'x, A=[[4,1],[1,2]], b=[1,1]."""
    A = np.array([[4.0, 1.0], [1.0, 2.0]]); b = np.array([1.0, 1.0])
    node = LocalData(np.linalg.cholesky(A).T, np.linalg.solve(np.linalg.cholesky(A), b), 1.0)
    prob = ElasticNet([node], lam1=0.0, lam2=0.0)
    prob.mask[:] = 0
    x, hist = proximal_gd(prob, iters=200)
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-8)
    assert all(np.diff(hist["obj"]) <= 1e-12)               # alpha = 1/L never increases f


def test_fista_matches_closed_form_ridge(synthetic_nodes):
    nodes, _ = synthetic_nodes
    prob = ElasticNet(nodes, lam1=0.0, lam2=1e-2)
    x, _ = fista(prob, iters=2000)
    exact = np.linalg.solve(prob.G + prob.lam2 * np.diag(prob.mask), prob.h)
    assert np.allclose(x, exact, atol=1e-7)


def test_l1_gives_exact_zeros_and_optimality(synthetic_nodes):
    _, prob = synthetic_nodes
    x, _ = fista(prob, iters=3000)
    assert np.sum(x[1:] == 0) >= 1                          # true zeros are recovered
    g = prob.smooth_grad(x)                                 # KKT: |g_j| <= lam1 where x_j = 0
    zero = (x == 0) & (prob.mask > 0)
    assert np.all(np.abs(g[zero]) <= prob.lam1 + 1e-6)


def test_ista_and_fista_agree(synthetic_nodes):
    _, prob = synthetic_nodes
    xi, _ = proximal_gd(prob, 5000); xf, _ = fista(prob, 3000)
    assert abs(prob.value(xi) - prob.value(xf)) < 1e-9


def test_genetic_algorithm_improves(synthetic_nodes):
    _, prob = synthetic_nodes
    x, hist = genetic_algorithm(prob, pop_size=30, gens=80, seed=1)
    assert hist["obj"][-1] < 0.5 * hist["obj"][0]
    assert all(np.diff(hist["obj"]) <= 1e-12)              # elitism: best never gets worse
