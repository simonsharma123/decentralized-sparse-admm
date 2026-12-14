import os
import numpy as np
import pytest
from dsopt import LocalData, ElasticNet

CSV = os.path.join(os.path.dirname(__file__), "..", "data", "UAErealestate.csv")


@pytest.fixture
def synthetic_nodes():
    """4 small non-IID nodes with a sparse true model (fast, no CSV needed)."""
    rng = np.random.default_rng(0)
    d, n_per = 8, 60
    w_true = np.r_[1.0, 2.0, -1.5, 0, 0, 0.5, 0, 0]
    parts = []
    for i in range(4):
        X = rng.normal(size=(n_per, d - 1)) + rng.normal(size=d - 1) * 0.5   # shifted per node
        A = np.hstack([np.ones((n_per, 1)), X])
        parts.append((A, A @ w_true + 0.1 * rng.normal(size=n_per)))
    N = 4 * n_per
    nodes = [LocalData(A, b, N) for A, b in parts]
    return nodes, ElasticNet(nodes, lam1=1e-2, lam2=1e-3)


@pytest.fixture(scope="session")
def uae_df():
    if not os.path.exists(CSV):
        pytest.skip("data/UAErealestate.csv not found")
    from dsopt import load_uae
    return load_uae(CSV)
