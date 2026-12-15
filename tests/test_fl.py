import numpy as np
import torch

from src import data as D
from src import fl as F
from src import privacy as PV


def test_secure_aggregation_equals_weighted_average():
    torch.manual_seed(0)
    states = [{"w": torch.randn(50), "b": torch.randn(3)} for _ in range(3)]
    weights = [100, 300, 600]
    agg = PV.SecureAggregator()
    out = agg(states, weights, skip=(), rnd=1)
    ref = F.aggregate(states, weights)
    assert torch.allclose(out["w"].float(), ref["w"].float(), atol=1e-4)
    assert agg.log[-1]["mean_abs_corr_masked_vs_true"] < 0.2


def test_partitions_cover_and_disjoint():
    y = np.r_[np.ones(300), np.zeros(700)].astype(int)
    for kind in ("iid", "dirichlet", "quantity"):
        parts = D.partition(y, kind, 3, alpha=0.3)
        allidx = np.concatenate(parts)
        assert len(allidx) == len(np.unique(allidx)) == 1000
    lr = D.partition(y, "label_rates", 3, rates=(0.4, 0.1, 0.22))
    assert abs(y[lr[0]].mean() - 0.4) < 0.02 and abs(y[lr[1]].mean() - 0.1) < 0.02


def test_federated_standardisation_matches_pooled():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 2, size=(600, 4))
    splits = D.client_splits(np.array_split(np.arange(600), 3))
    Z = D.federated_standardisation(X, splits)
    tr = np.concatenate([s["train"] for s in splits])
    assert np.allclose(Z[tr].mean(0), 0, atol=1e-6) and np.allclose(Z[tr].std(0), 1, atol=1e-6)


def test_dp_epsilon_decreases_with_noise():
    e1 = PV.epsilon(0.8, 0.01, 1000, 1e-5)
    e2 = PV.epsilon(2.0, 0.01, 1000, 1e-5)
    assert e2 < e1
