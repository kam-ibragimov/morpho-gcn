"""Tests for MorphoGCN model — run with synthetic data, no real images needed."""
import numpy as np
import pytest
import torch

from morpho_gcn.model import MorphoGCN


def _make_connection_map(n):
    return np.ones((n, n), dtype=float)


def test_morpho_gcn_forward():
    n_nodes = 4
    embed_dim = 8
    conn = _make_connection_map(n_nodes)
    model = MorphoGCN(num_nodes=list(range(n_nodes)), embed_dim=embed_dim,
                      connection_matrix=conn, L=1)

    raw_features = [torch.randn(3, 5) for _ in range(n_nodes)]
    noisy_metrics = [torch.randn(3) for _ in range(n_nodes)]

    out = model(raw_features, noisy_metrics)
    assert out.shape == (n_nodes,), f"Expected ({n_nodes},), got {out.shape}"


def test_morpho_gcn_output_is_finite():
    n_nodes = 3
    conn = _make_connection_map(n_nodes)
    model = MorphoGCN(num_nodes=list(range(n_nodes)), embed_dim=8,
                      connection_matrix=conn)
    raw_features = [torch.randn(5, 6) for _ in range(n_nodes)]
    noisy_metrics = [torch.randn(5) for _ in range(n_nodes)]
    out = model(raw_features, noisy_metrics)
    assert torch.all(torch.isfinite(out)), "Model output contains NaN or Inf"
