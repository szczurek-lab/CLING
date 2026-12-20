"""Reproducibility tests.

A fixed seed must yield identical results across independent runs. This is
essential for downstream analyses (factor interpretation, GSEA, etc.) and
for honest reporting in the paper.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import linalg

import cling
from cling.utils.init import pca_initialization


def _make_views(seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((60, 4))
    views = []
    for d in [40, 30, 20]:
        W = rng.standard_normal((d, 4)) * (rng.random((d, 4)) > 0.5)
        views.append(Z @ W.T + 0.3 * rng.standard_normal((60, d)))
    return views


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard"])
def test_fit_is_deterministic_under_seed(variant: str) -> None:
    """Two fits with the same seed produce identical factors, weights, and ELBO."""
    views = _make_views(seed=0)
    opts = cling.TrainingOptions(
        max_iter=30, convergence_mode="slow",
        prune_warmup=10, prune_every=10,
        prune_threshold=0.01, verbose=False,
    )
    a = cling.fit(views, K_init=12, variant=variant, seed=0, training=opts)
    b = cling.fit(views, K_init=12, variant=variant, seed=0, training=opts)

    assert a.K == b.K
    assert np.allclose(a.get_factors(), b.get_factors())
    for Wa, Wb in zip(a.get_weights(), b.get_weights()):
        assert np.allclose(Wa, Wb)
    assert abs(a.training.final_elbo - b.training.final_elbo) < 1e-9
    assert a.training.n_iterations == b.training.n_iterations


@pytest.mark.parametrize("legacy_api", [False, True])
def test_arpack_initialization_matches_truncated_svd(monkeypatch, legacy_api):
    x = np.random.default_rng(42).standard_normal((30, 12))
    if legacy_api:
        svds = linalg.svds

        def legacy_svds(a, k, *, random_state):
            assert random_state == 7
            start = np.random.default_rng(random_state).standard_normal(min(a.shape))
            return svds(a, k=k, v0=start)

        monkeypatch.setattr(linalg, "svds", legacy_svds)

    z, weights = pca_initialization([x], K=3, seed=7, solver="arpack")
    u, s, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    expected = (u[:, :3] * s[:3]) @ vt[:3]
    np.testing.assert_allclose(z @ weights[0].T, expected, rtol=1e-10, atol=1e-10)
