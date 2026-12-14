import numpy as np
import pytest
from dsopt import check_gradient
from dsopt.nonconvex import ParamVector, MLP, GD, Adam, PerturbedAdam, train, saddle_quartic


def test_param_vector_round_trip_and_shape_check():
    pv = ParamVector([(3, 4), (4,), (4, 1), (1,)])
    th = np.arange(pv.dim, dtype=float)
    assert np.array_equal(pv.flatten(pv.unflatten(th)), th)
    with pytest.raises(ValueError):
        pv.flatten([np.zeros((2, 2))] + pv.unflatten(th)[1:])


def test_mlp_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 5)), rng.normal(size=40)
    net = MLP([5, 6, 4, 1])
    err, ok = check_gradient(lambda t: net.loss_grad(t, X, y)[0],
                             lambda t: net.loss_grad(t, X, y)[1], net.pv.dim, scale=0.5)
    assert ok, err


def test_zero_weights_are_a_stationary_point():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 4)), rng.normal(size=50)
    net = MLP([4, 8, 1]); th = net.init("zero")
    th[-1] = y.mean()                                        # output bias at the mean
    assert np.linalg.norm(net.loss_grad(th, X, y)[1]) < 1e-12


def test_perturbation_escapes_strict_saddle_gd_does_not():
    start = np.array([2.0, 0.0])                             # on the saddle's stable manifold
    _, h_gd = train(saddle_quartic, start, GD(0.1), 500)
    _, h_adam = train(saddle_quartic, start, Adam(0.05), 500)
    _, h_pa = train(saddle_quartic, start, PerturbedAdam(0.05, g_thresh=1e-3), 500)
    assert abs(h_gd["loss"][-1]) < 1e-6 and abs(h_adam["loss"][-1]) < 1e-6   # stuck at saddle
    assert h_pa["loss"][-1] < -0.24 and h_pa["kicks"] >= 1                    # reaches minimum
