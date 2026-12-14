import numpy as np
from dsopt import ring, ring_mixing_matrix, prox_dgd, run_dadmm, consensus_error, fista


def test_ring_topology():
    nb = ring(5)
    assert all(len(v) == 2 for v in nb.values())
    assert all(i in nb[j] for i in nb for j in nb[i])       # undirected
    assert ring(2) == {0: [1], 1: [0]}


def test_mixing_matrix_doubly_stochastic():
    for n in (2, 4, 8):
        W = ring_mixing_matrix(n)
        assert np.allclose(W.sum(0), 1) and np.allclose(W.sum(1), 1) and np.allclose(W, W.T)


def test_dadmm_reaches_centralized_optimum(synthetic_nodes):
    nodes, prob = synthetic_nodes
    x_star, _ = fista(prob, 3000)
    res = run_dadmm(nodes, prob.lam1, prob.lam2, iters=300, c=0.1)
    x = res["X"][-1].mean(0)
    assert np.linalg.norm(x - x_star) / np.linalg.norm(x_star) < 1e-5
    assert consensus_error(res["X"])[-1] < 1e-6


def test_dadmm_only_sends_model_vectors(synthetic_nodes):
    nodes, prob = synthetic_nodes
    res = run_dadmm(nodes, prob.lam1, prob.lam2, iters=10)
    # 2 neighbours x 4 nodes x (10 iterations + 1 initial exchange), each a d-vector
    assert res["messages"] == 8 * 11
    assert res["bytes"] == res["messages"] * prob.d * 8


def test_dgd_reaches_consensus_but_not_exact(synthetic_nodes):
    nodes, prob = synthetic_nodes
    x_star, _ = fista(prob, 3000)
    x, hist = prox_dgd(nodes, prob.lam1, prob.lam2, iters=500, monitor=prob.value)
    assert hist["consensus"][-1] < hist["consensus"][10]
    assert prob.value(x) >= prob.value(x_star) - 1e-12      # never beats the optimum
