"""Reproduce every result table and figure.

    python experiments/run_all.py --data data/UAErealestate.csv

Writes results/results.json and figures/*.png. About 1-2 minutes on a laptop CPU.
"""
import argparse, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dsopt import (load_uae, build_problem, evaluate, fista, proximal_gd, genetic_algorithm,
                           prox_dgd, run_dadmm, consensus_error, LocalData, ElasticNet)
from dsopt.objectives import lsq_grad_loops, lsq_grad_numpy, lsq_grad_gram, soft_threshold
from dsopt import ElasticNet
from dsopt.nonconvex import MLP, GD, Adam, PerturbedAdam, train

# fixed colour per method (same everywhere)
COL = {"GA": "#f2a600", "Prox-GD (1/L)": "#257de0", "FISTA": "#00b894",
       "Prox-DGD": "#ec4647", "D-ADMM": "#6a4ce2"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "legend.frameon": False, "savefig.dpi": 300})
TOL = 1e-4


def rel_gap(hist_obj, F):
    return np.maximum(np.abs(np.array(hist_obj) - F) / F, 1e-16)


def first_below(arr, tol=TOL):
    idx = np.where(np.asarray(arr) < tol)[0]
    return int(idx[0]) + 1 if len(idx) else None


def fit_rate(gap, lo=1e-2, hi=1e-9):
    """Empirical linear rate q: slope of log(gap) over the range where lo > gap > hi."""
    k = np.where((gap < lo) & (gap > hi))[0]
    if len(k) < 5: return None
    return float(np.exp(np.polyfit(k, np.log(gap[k]), 1)[0]))


def main(path):
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    R = {}
    df = load_uae(path)
    prob, nodes, parts, sc = build_problem(df)
    R["data"] = dict(rows_clean=len(df), features=prob.d, train_rows=[len(p["ytr"]) for p in parts],
                     test_rows=int(sum(len(p["yte"]) for p in parts)))
    L, mu = prob.lipschitz(); R["L"], R["mu"] = L, mu

    # ---------- reference optimum ----------
    t0 = time.perf_counter(); x_star, _ = fista(prob, 5000); t_ref = time.perf_counter() - t0
    F = prob.value(x_star)

    # ---------- E1: convergence on the 4 emirate servers ----------
    IT = 400
    runs = {}
    t0 = time.perf_counter(); xg, hg = genetic_algorithm(prob, gens=IT, seed=0); tg = time.perf_counter() - t0
    runs["GA"] = (xg, rel_gap(hg["obj"], F), tg)
    t0 = time.perf_counter(); xi, hi = proximal_gd(prob, IT); ti = time.perf_counter() - t0
    runs["Prox-GD (1/L)"] = (xi, rel_gap(hi["obj"], F), ti)
    t0 = time.perf_counter(); xf, hf = fista(prob, IT); tf = time.perf_counter() - t0
    runs["FISTA"] = (xf, rel_gap(hf["obj"], F), tf)
    t0 = time.perf_counter(); xd, hd = prox_dgd(nodes, prob.lam1, prob.lam2, IT, monitor=prob.value)
    td = time.perf_counter() - t0
    runs["Prox-DGD"] = (xd, rel_gap(hd["obj"], F), td)
    res = run_dadmm(nodes, prob.lam1, prob.lam2, IT, c=0.1)
    Xa = res["X"]; xa = Xa[-1].mean(0)
    gap_a = rel_gap([prob.value(Xa[k].mean(0)) for k in range(IT)], F)
    cons_a = consensus_error(Xa)
    runs["D-ADMM"] = (xa, gap_a, res["runtime"])

    conv = {}
    for name, (x, gap, secs) in runs.items():
        k = first_below(gap) if name != "D-ADMM" else first_below(np.maximum(gap, cons_a))
        rmse, r2 = evaluate(x, parts, sc)
        conv[name] = dict(iters_to_tol=k, final_gap=float(gap[-1]), rate=fit_rate(gap),
                          runtime_s=secs, ms_per_iter=1000 * secs / IT, test_rmse=rmse, test_r2=r2,
                          nonzero=int(np.sum(np.abs(x[1:]) > 1e-8)),
                          dist_to_opt=float(np.linalg.norm(x - x_star) / np.linalg.norm(x_star)))
    conv["Prox-DGD"]["consensus_final"] = float(hd["consensus"][-1])
    conv["D-ADMM"]["consensus_final"] = float(cons_a[-1])
    R["convergence"] = conv
    R["theory"] = dict(ista_rate=1 - mu / L, fista_rate=1 - np.sqrt(mu / L))
    R["comm"] = dict(KB_per_iter=res["bytes"] / (IT + 1) / 1024, edges=res["edges"],
                     raw_data_KB=sum(p["Xtr"].nbytes + p["ytr"].nbytes for p in parts) / 1024)
    R["optimum"] = dict(F=F, ref_time_s=t_ref, rmse=evaluate(x_star, parts, sc)[0],
                        r2=evaluate(x_star, parts, sc)[1], nonzero=int(np.sum(np.abs(x_star[1:]) > 1e-8)))

    # local-only models (each node alone)
    local = {}
    for i, name in enumerate(["Dubai", "Abu Dhabi", "Sharjah", "Ajman+UAQ"]):
        n = len(parts[i]["ytr"])
        p_i = ElasticNet([LocalData(nodes[i].A, nodes[i].b, n)], prob.lam1, prob.lam2)
        x_i, _ = fista(p_i, 3000)
        local[name] = dict(zip(["test_rmse", "test_r2"], evaluate(x_i, parts, sc)))
    R["local_only"] = local

    # ---------- E2: runtime of the gradient kernels ----------
    A, b = nodes[0].A, nodes[0].b; xx = np.random.default_rng(0).normal(size=prob.d)
    kern = {}
    for n in [500, 2000, len(b)]:
        An, bn = A[:n], b[:n]; G, h = An.T @ An / n, An.T @ bn / n
        tm = {}
        for nm, fn, reps in [("loops", lambda: lsq_grad_loops(xx, An, bn, n), 1 if n > 600 else 3),
                             ("numpy", lambda: lsq_grad_numpy(xx, An, bn, n), 50),
                             ("gram", lambda: lsq_grad_gram(xx, G, h), 2000)]:
            if nm == "loops" and n > 2000: continue
            ts = []
            for _ in range(reps):
                s = time.perf_counter(); fn(); ts.append(time.perf_counter() - s)
            tm[nm] = 1000 * float(np.median(ts))
        kern[n] = tm
    R["kernels_ms"] = kern

    # ---------- E3: scalability 2-16 nodes ----------
    scal = {}; curves = {}
    for n in [2, 4, 8, 16]:
        pr, nd, pa, s_ = build_problem(df, split="community", n_nodes=n)
        xs, _ = fista(pr, 5000); Fs = pr.value(xs)
        r_ = run_dadmm(nd, pr.lam1, pr.lam2, 600, c=0.1)
        cn = consensus_error(r_["X"])
        gp = rel_gap([pr.value(r_["X"][k].mean(0)) for k in range(0, 600)], Fs)
        k = first_below(np.maximum(gp, cn))
        pi = r_["bytes"] / 601
        scal[n] = dict(iters=k, runtime_s=r_["runtime"], ms_per_iter=1000 * r_["runtime"] / 600,
                       KB_per_iter=pi / 1024, KB_total=pi * k / 1024 if k else None,
                       rows_per_node=int(np.mean([len(p["ytr"]) for p in pa])),
                       test_rmse=evaluate(r_["X"][-1].mean(0), pa, s_)[0])
        curves[n] = cn
    R["scalability"] = scal

    # ---------- E4: penalty c ----------
    csw = {}
    for c in [0.05, 0.1, 0.2, 0.5]:
        r_ = run_dadmm(nodes, prob.lam1, prob.lam2, 800, c=c)
        g_ = rel_gap([prob.value(r_["X"][k].mean(0)) for k in range(800)], F)
        csw[c] = first_below(np.maximum(g_, consensus_error(r_["X"])))
    R["c_sweep"] = csw

    # ---------- E5: saddle escape on a UAE network ----------
    Xtr = np.vstack([nd_.A[:, 1:] for nd_ in nodes]); ytr = np.concatenate([nd_.b for nd_ in nodes])
    ys = (ytr - ytr.mean()) / ytr.std()
    net = MLP([Xtr.shape[1], 16, 1]); obj = lambda t: net.loss_grad(t, Xtr, ys)
    sad = {}; sad_curves = {}
    for name, opt in [("GD", GD(0.1)), ("Adam", Adam(0.01)), ("PerturbedAdam", PerturbedAdam(0.01))]:
        th, h = train(obj, net.init("zero"), opt, 600)
        esc = first_below(np.array(h["loss"]) / 0.5, 0.9)
        sad[name] = dict(final_loss=h["loss"][-1], escape_iter=esc, kicks=h["kicks"], time_s=h["time"])
        sad_curves[name] = h["loss"]
    R["saddle"] = sad

    # ---------- E6: step-size sensitivity (descent-lemma check) ----------
    steps = {}
    for mult in (0.5, 1.0, 1.9, 2.1):
        x = np.zeros(prob.d); g = None
        for k in range(200):
            x = soft_threshold(x - mult / L * prob.smooth_grad(x), mult * prob.lam1 / L, prob.mask)
            v = prob.value(x)
            if not np.isfinite(v) or v > 1e12:
                g = "diverged"; break
        if g is None:
            g = float((prob.value(x) - F) / F)
        steps[str(mult)] = g
    R["step_sizes"] = steps

    # ---------- E7: sparsity sweep and learned coefficients ----------
    sweep = []
    for lam in (1e-4, 1e-3, 5e-3, 1e-2, 3e-2, 1e-1):
        p2 = ElasticNet(nodes, lam, prob.lam2); x2, _ = fista(p2, 4000)
        r_, q_ = evaluate(x2, parts, sc)
        sweep.append(dict(lam1=lam, nonzero=int(np.sum(np.abs(x2[1:]) > 1e-8)), rmse=r_, r2=q_))
    R["lambda_sweep"] = sweep
    w = x_star[1:]; order = np.argsort(-np.abs(w))
    R["top_coefficients"] = [dict(feature=sc["cols"][i], weight=float(w[i])) for i in order[:10]]
    R["zero_coefficients"] = [sc["cols"][i] for i in range(len(w)) if abs(w[i]) <= 1e-8]

    json.dump(R, open("results/results.json", "w"), indent=1, default=float)

    # ---------- figures ----------
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for name, (_, gap, _) in runs.items():
        ax[0].semilogy(np.arange(1, len(gap) + 1), gap, color=COL[name], label=name)
    ax[0].axhline(TOL, color=INK2, ls=":", lw=1)
    ax[0].set(xlabel="iteration (generation for GA)", ylabel="relative objective gap", ylim=(1e-13, 1e3),
              title="(a) Convergence, 4 emirate servers")
    ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, columnspacing=1)
    for n, cn in curves.items():
        ax[1].semilogy(np.arange(1, len(cn) + 1), np.maximum(cn, 1e-14), label=f"{n} nodes",
                       color=["#257de0", "#f47230", "#00b894", "#6a4ce2"][[2, 4, 8, 16].index(n)])
    ax[1].axhline(TOL, color=INK2, ls=":", lw=1)
    ax[1].set(xlabel="iteration", ylabel=r"consensus error $\max_i\|x_i-\bar x\|$",
              title="(b) D-ADMM consensus vs. network size", ylim=(1e-13, 10))
    ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, columnspacing=1)
    fig.tight_layout(); fig.savefig("figures/fig_convergence.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ns = list(scal); it = [scal[n]["iters"] for n in ns]; ms = [scal[n]["ms_per_iter"] for n in ns]
    ax[0].plot(ns, it, "o-", color="#257de0", ms=5)
    for n, v in zip(ns, it): ax[0].annotate(str(v), (n, v), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=7, color=INK)
    ax[0].set(xscale="log", xticks=ns, xticklabels=ns, xlabel="nodes on ring", ylabel="iterations to 1e-4", ylim=(0, 420),
              title="(a) Iterations to converge")
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].plot(ns, ms, "o-", color="#257de0", ms=5)
    for n, v in zip(ns, ms): ax[1].annotate(f"{v:.1f}", (n, v), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=7, color=INK)
    ax[1].set(xscale="log", xticks=ns, xticklabels=ns, xlabel="nodes on ring", ylabel="wall-clock ms per iteration", ylim=(0, 7.5),
              title="(b) Runtime per iteration (threads)")
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout(); fig.savefig("figures/fig_scalability.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for name, c in [("GD", INK2), ("Adam", "#f47230"), ("PerturbedAdam", "#257de0")]:
        ax.plot(sad_curves[name], color=c, label=name, ls="--" if name == "Adam" else "-")
    ax.axhline(0.5, color=INK2, ls=":", lw=1)
    ax.set(xlabel="iteration", ylabel="train loss (standardised)", title="Escaping the saddle at θ = 0")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("figures/fig_saddle.png"); plt.close(fig)

    # ---- narrow single-column versions of the figures (3.4 in wide) ----
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    for name, (_, gap, _) in runs.items():
        ax.semilogy(np.arange(1, len(gap) + 1), gap, color=COL[name], label=name, lw=1.3)
    ax.axhline(TOL, color=INK2, ls=":", lw=1)
    ax.set(xlabel="iteration (generation for GA)", ylabel="relative objective gap", ylim=(1e-13, 1e3))
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, columnspacing=0.8)
    fig.tight_layout(); fig.savefig("figures/col_convergence.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for n, cn in curves.items():
        ax.semilogy(np.arange(1, len(cn) + 1), np.maximum(cn, 1e-14), label=f"{n} nodes", lw=1.3,
                    color=["#257de0", "#f47230", "#00b894", "#6a4ce2"][[2, 4, 8, 16].index(n)])
    ax.axhline(TOL, color=INK2, ls=":", lw=1)
    ax.set(xlabel="iteration", ylabel="consensus error", ylim=(1e-13, 10))
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4, columnspacing=0.8)
    fig.tight_layout(); fig.savefig("figures/col_consensus.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75))
    for a, vals, lab, fmt, top in [(ax[0], it, "iterations to 1e-4", "{:.0f}", 450), (ax[1], ms, "ms per iteration", "{:.1f}", 8)]:
        a.plot(ns, vals, "o-", color="#257de0", ms=4, lw=1.3)
        for j, (n, v) in enumerate(zip(ns, vals)):
            a.annotate(fmt.format(v), (n, v), xytext=(4, 2) if j == 0 else (-3, 5), textcoords="offset points",
                       ha="left" if j == 0 else "right", va="bottom", fontsize=6, color=INK)
        a.set(xscale="log", xticks=ns, xticklabels=ns, xlabel="nodes", ylabel=lab, ylim=(0, top))
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.tick_params(labelsize=6.5)
        a.xaxis.label.set_size(7); a.yaxis.label.set_size(7)
    fig.tight_layout(); fig.savefig("figures/col_scaling.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for name, c in [("GD", INK2), ("Adam", "#f47230"), ("PerturbedAdam", "#257de0")]:
        ax.plot(sad_curves[name], color=c, label=name, ls="--" if name == "Adam" else "-", lw=1.3)
    ax.set(xlabel="iteration", ylabel="train loss")
    ax.legend(fontsize=6.5); fig.tight_layout(); fig.savefig("figures/col_saddle.png"); plt.close(fig)

    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/UAErealestate.csv")
    main(ap.parse_args().data)
