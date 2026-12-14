"""Glue: CSV -> private node statistics -> global objective, plus test-set metrics."""
import numpy as np
from .data import load_uae, Featurizer, emirate_split, community_split, make_partitions, global_scaling, design
from .objectives import ElasticNet, LocalData

LAM1, LAM2 = 5e-3, 1e-3      # L1 (sparsity) and L2 strengths


def build_problem(df, split="emirate", n_nodes=4, lam1=LAM1, lam2=LAM2, top_k_comm=30):
    """Returns (problem, node statistics, partitions, scaling).
    split='emirate' gives the 4 real servers; split='community' gives n_nodes balanced nodes."""
    feat = Featurizer(df, top_k_comm)
    masks = emirate_split(df) if split == "emirate" else community_split(df, n_nodes)
    parts, cols = make_partitions(df, masks, feat)
    mu, sd, n_tot = global_scaling(parts)
    nodes = [LocalData(design(p["Xtr"], mu, sd), p["ytr"], n_tot) for p in parts]
    prob = ElasticNet(nodes, lam1, lam2)
    return prob, nodes, parts, dict(mu=mu, sd=sd, n=n_tot, cols=cols)


def evaluate(x, parts, scaling):
    """Test RMSE (log price) and R^2 over all nodes' held-out rows."""
    pred = np.concatenate([design(p["Xte"], scaling["mu"], scaling["sd"]) @ x for p in parts])
    y = np.concatenate([p["yte"] for p in parts])
    sse = np.sum((pred - y) ** 2)
    return float(np.sqrt(sse / len(y))), float(1 - sse / np.sum((y - y.mean()) ** 2))
