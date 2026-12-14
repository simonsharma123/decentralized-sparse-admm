"""UAE real-estate data: cleaning, features, private partitions and global scaling.

Every node (server) keeps its own rows. The only statistics that ever leave a node
are aggregate sums (n, sum x, sum x^2), used once to standardise features the same
way everywhere.
"""
import numpy as np
import pandas as pd

EMIRATES = ["Dubai", "Abu Dhabi", "Sharjah", "Ajman"]


def load_uae(path, seed=42, test_frac=0.2):
    """Read and clean UAErealestate.csv. Adds emirate, community, numeric columns
    and a fixed random train/test flag (`is_test`)."""
    df = pd.read_csv(path)
    df["emirate"] = df["location"].str.split(",").str[-1].str.strip()
    df["community"] = df["location"].str.split(",").str[-2].str.strip()
    df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(",", ""), errors="coerce")
    df["area"] = pd.to_numeric(df["Area"].astype(str).str.replace(",", "")
                               .str.replace("sqft", "").str.strip(), errors="coerce")
    df["beds"] = pd.to_numeric(df["no_ of_ beds"].replace("Studio", "0"), errors="coerce")
    df["baths"] = pd.to_numeric(df["No_of_Baths"], errors="coerce")
    df = df.dropna(subset=["price", "area", "beds", "baths", "community"])
    df = df[(df.price > 1e5) & (df.area > 100)]
    ppsf = df.price / df.area                       # drop extreme price-per-sqft outliers
    df = df[(ppsf > ppsf.quantile(0.01)) & (ppsf < ppsf.quantile(0.99))].reset_index(drop=True)
    df["is_test"] = np.random.default_rng(seed).random(len(df)) < test_frac
    return df


class Featurizer:
    """Fixed feature layout shared by all nodes: log area, beds, baths, one-hot
    property type, emirate and the top-k communities. Target is log(price)."""

    def __init__(self, df, top_k_comm=30):
        self.ptypes = sorted(df["property_type"].unique())
        self.top_comm = list(df["community"].value_counts().index[:top_k_comm])

    def __call__(self, d):
        X = pd.DataFrame({"log_area": np.log(d.area), "beds": d.beds, "baths": d.baths})
        for p in self.ptypes[1:]:
            X[f"type_{p}"] = (d.property_type == p).astype(float)
        for e in EMIRATES[1:]:
            X[f"emirate_{e}"] = (d.emirate == e).astype(float)
        for c in self.top_comm:
            X[f"comm_{c}"] = (d.community == c).astype(float)
        return X.values.astype(float), np.log(d.price.values), list(X.columns)


def emirate_split(df):
    """4 nodes: Dubai | Abu Dhabi | Sharjah | Ajman + Umm Al Quwain (non-IID by design)."""
    return [df.emirate == "Dubai", df.emirate == "Abu Dhabi", df.emirate == "Sharjah",
            df.emirate.isin(["Ajman", "Umm Al Quwain"])]


def community_split(df, n):
    """n nodes; whole communities are assigned greedily so row counts stay balanced."""
    load, node_of = np.zeros(n), {}
    for c, cnt in df["community"].value_counts().items():
        k = int(np.argmin(load)); node_of[c] = k; load[k] += cnt
    node = df["community"].map(node_of)
    return [node == k for k in range(n)]


def make_partitions(df, masks, featurizer):
    """One private dict per node: Xtr, ytr, Xte, yte."""
    parts, cols = [], None
    for m in masks:
        d = df[m]
        Xtr, ytr, cols = featurizer(d[~d.is_test])
        Xte, yte, _ = featurizer(d[d.is_test])
        parts.append(dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte))
    return parts, cols


def global_scaling(parts):
    """Pooled mean / std computed from per-node aggregate sums only."""
    n = sum(len(p["ytr"]) for p in parts)
    s1 = sum(p["Xtr"].sum(0) for p in parts)
    s2 = sum((p["Xtr"] ** 2).sum(0) for p in parts)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-12))
    return mu, sd, n


def design(X, mu, sd):
    """Standardised design matrix with an intercept column first."""
    return np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
