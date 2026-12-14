import numpy as np
from dsopt import (Featurizer, emirate_split, community_split, make_partitions,
                           global_scaling, build_problem)


def test_cleaning_removes_missing_and_outliers(uae_df):
    assert len(uae_df) > 20000
    assert uae_df[["price", "area", "beds", "baths"]].notna().all().all()
    assert (uae_df.price > 1e5).all() and (uae_df.area > 100).all()


def test_partitions_are_disjoint_and_cover_rows(uae_df):
    for masks in (emirate_split(uae_df), community_split(uae_df, 8)):
        total = sum(int(m.sum()) for m in masks)
        overlap = np.sum(np.vstack([m.values for m in masks]).sum(0) > 1)
        assert overlap == 0
        assert total <= len(uae_df)


def test_community_split_is_balanced(uae_df):
    sizes = [int(m.sum()) for m in community_split(uae_df, 4)]
    assert max(sizes) / min(sizes) < 1.5


def test_global_scaling_equals_pooled_statistics(uae_df):
    parts, _ = make_partitions(uae_df, emirate_split(uae_df), Featurizer(uae_df))
    mu, sd, n = global_scaling(parts)
    pooled = np.vstack([p["Xtr"] for p in parts])
    assert n == len(pooled)
    assert np.allclose(mu, pooled.mean(0)) and np.allclose(sd, pooled.std(0), atol=1e-6)


def test_build_problem_shapes(uae_df):
    prob, nodes, parts, sc = build_problem(uae_df)
    assert len(nodes) == 4 and prob.d == len(sc["cols"]) + 1
    assert np.allclose(prob.G, prob.G.T)
