# Decentralized Sparse Regression Without Data Sharing

`dsopt` trains one sparse (elastic-net) regression model across several servers that
never share their data rows. Each server keeps its own records and exchanges only
model vectors with its neighbours on a ring. The core algorithm is decentralized
consensus ADMM with a proximal (L1) local solver. Everything is written from scratch
in NumPy.

## Key results

On 24,560 UAE property listings split across four servers (Dubai, Abu Dhabi, Sharjah,
Ajman + Umm Al Quwain):

| | Value |
|---|---|
| Rounds to reach relative gap and consensus error below 1e-4 | 79 |
| Final distance from the pooled-data model | 1.1e-7 (relative) |
| Test R² (decentralized = pooled) | 0.860 |
| Non-zero coefficients | 38 of 43 |
| Data sent until convergence | 217 KB (raw training data: 6.6 MB) |
| Servers tested | 2, 4, 8, 16 (same model at every size) |

## Installation

```bash
git clone https://github.com/simonsharma123/decentralized-sparse-admm.git
cd decentralized-sparse-admm
pip install -r requirements.txt      # numpy, pandas, matplotlib, pytest
pip install -e .                     # optional: install dsopt as a package
```

Then download the dataset (see [Data](#data)) to `data/UAErealestate.csv`.

Python 3.9 or newer.

## Quick start

```python
from dsopt import load_uae, build_problem, evaluate, fista, run_dadmm

df = load_uae("data/UAErealestate.csv")
prob, nodes, parts, scaling = build_problem(df)          # 4 private servers

res = run_dadmm(nodes, prob.lam1, prob.lam2, iters=300)  # one thread per server
x = res["X"][-1].mean(0)                                 # agreed model
print(evaluate(x, parts, scaling))                       # (test RMSE, R²)
```

Or run `python examples/quickstart.py`.

## Reproducing the results

```bash
pytest                              # 25 unit tests, about 2 s
python experiments/run_all.py       # all tables and figures, about 30 s
```

Outputs go to `results/results.json` and `figures/`. Runtimes depend on the machine;
all other numbers are deterministic (fixed seeds).

## Package layout

```
dsopt/
  data.py           cleaning, features, server splits, scaling from aggregate sums
  objectives.py     elastic-net objective, L1 proximal operator, gradient backends
  optimizers.py     proximal gradient (1/L), FISTA with restart, genetic algorithm
  decentralized.py  ring topology, proximal DGD, threaded decentralized ADMM
  nonconvex.py      parameter packing, MLP, GD / Adam / PerturbedAdam
  gradcheck.py      central-difference gradient checker
  pipeline.py       CSV -> server statistics -> problem; test metrics
tests/              unit tests
experiments/        run_all.py
examples/           quickstart.py
data/               dataset download instructions
```

## How the decentralized solver works

Each server *i* holds rows `A_i` and targets `b_i` and minimizes its share `f_i` of

    F(x) = 1/(2N) Σ_i ||A_i x − b_i||² + λ1 ||x||₁ + λ2/2 ||x||²

Each round, server *i*:

1. solves `min_x f_i(x) + α_iᵀx + c Σ_j ||x − (x_i + x_j)/2||²` with warm-started FISTA,
2. sends `x_i` (44 numbers) to both ring neighbours,
3. updates its dual variable `α_i ← α_i + c Σ_j (x_i − x_j)`.

Servers run as Python threads with one message queue per directed link.

## Tests

The tests check data cleaning and disjoint partitions; that scaling from aggregate
sums equals pooled scaling; gradients against finite differences (and that planted
bugs fail); agreement of the loop, NumPy and cached gradients; that the 1/L step never
increases the objective; that FISTA matches the closed-form ridge solution; the L1
optimality conditions; that decentralized ADMM reaches the centralized optimum while
sending only d-length vectors; and that PerturbedAdam leaves a strict saddle where
GD and Adam do not.

## Limitations

Threads on one machine stand in for servers, so network latency is not measured. The
ring is synchronous. Exchanged model vectors are not protected by formal privacy
guarantees.

## Data

The experiments use the [UAE Real Estate Dataset](https://www.kaggle.com/datasets/surajrajendragundre/uae-real-estate-dataset)
from Kaggle: UAE property listings with price, area, bedrooms, bathrooms, property
type and location. Download it and save it as `data/UAErealestate.csv`. The file is not
included here because its redistribution terms are not stated.

## Citation

See `CITATION.cff`.

## License

MIT (see `LICENSE`).
