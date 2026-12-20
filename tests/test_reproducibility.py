"""Reproducibility tests.

A fixed seed must yield identical results across independent runs. This is
essential for downstream analyses (factor interpretation, GSEA, etc.) and
for honest reporting in the paper.
"""

from __future__ import annotations

import numpy as np
import pytest

import cling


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
