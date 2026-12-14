import numpy as np
from dsopt import check_gradient, numerical_grad, relative_error
from dsopt.objectives import lsq_grad_loops, lsq_grad_numpy, lsq_grad_gram


def test_quadratic_gradient_passes():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(5, 5)); A = A @ A.T + np.eye(5); b = rng.normal(size=5)
    err, ok = check_gradient(lambda w: 0.5 * w @ A @ w - b @ w, lambda w: A @ w - b, 5)
    assert ok, err


def test_planted_bug_is_caught():
    A = np.diag([1.0, 2.0, 3.0])
    err, ok = check_gradient(lambda w: 0.5 * w @ A @ w, lambda w: -(A @ w), 3)   # wrong sign
    assert not ok and err > 0.5


def test_elastic_net_smooth_gradient(synthetic_nodes):
    _, prob = synthetic_nodes
    err, ok = check_gradient(prob.smooth, prob.smooth_grad, prob.d)
    assert ok, err


def test_three_backends_agree(synthetic_nodes):
    nodes, _ = synthetic_nodes
    n = nodes[0]; x = np.random.default_rng(2).normal(size=n.A.shape[1])
    g_loop = lsq_grad_loops(x, n.A, n.b, n.N)
    g_np = lsq_grad_numpy(x, n.A, n.b, n.N)
    g_gram = lsq_grad_gram(x, n.G, n.h)
    assert relative_error(g_loop, g_np) < 1e-12 and relative_error(g_np, g_gram) < 1e-12


def test_numerical_grad_of_linear_function_is_exact():
    c = np.array([1.0, -2.0, 0.5])
    assert np.allclose(numerical_grad(lambda w: c @ w, np.zeros(3)), c)
