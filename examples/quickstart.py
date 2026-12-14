"""Train the sparse price model across the 4 emirate servers and compare with
pooling all data on one machine.

    python examples/quickstart.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dsopt import load_uae, build_problem, evaluate, fista, run_dadmm, consensus_error

df = load_uae(os.path.join(os.path.dirname(__file__), "..", "data", "UAErealestate.csv"))
prob, nodes, parts, scaling = build_problem(df)                 # 4 private servers
print("train rows per server:", [len(p["ytr"]) for p in parts])

x_central, _ = fista(prob, iters=3000)                         # reference: pooled data
res = run_dadmm(nodes, prob.lam1, prob.lam2, iters=300)        # 4 threads, ring, no data shared
x_dec = res["X"][-1].mean(0)

print(f"D-ADMM runtime {res['runtime']:.2f}s, {res['bytes'] / 1024:.0f} KB sent in total")
print(f"consensus error {consensus_error(res['X'])[-1]:.1e}")
print(f"distance to centralized model {np.linalg.norm(x_dec - x_central) / np.linalg.norm(x_central):.1e}")
for name, x in [("centralized", x_central), ("decentralized", x_dec)]:
    rmse, r2 = evaluate(x, parts, scaling)
    print(f"{name:14s} test RMSE {rmse:.4f}  R2 {r2:.4f}  non-zero weights {np.sum(np.abs(x[1:]) > 1e-8)}")
