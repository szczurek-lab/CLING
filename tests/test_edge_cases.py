"""Edge-case tests: minimal latent dimension and minimal view count.

CLING is a multi-view factor model, but the implementation must still be
well-behaved at the degenerate boundaries:

* ``K_init=1``: only one latent factor.
* ``M=1``: a single view, which reduces to a single-view factor model.
"""

from __future__ import annotations

import numpy as np
import pytest

import cling


def _multi_view_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((40, 2))
    return [
        Z @ rng.standard_normal((d, 2)).T + 0.3 * rng.standard_normal((40, d))
        for d in (30, 20)
    ]


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_K_init_one(variant: str) -> None:
    """The model must run cleanly with a single latent factor."""
    views = _multi_view_data()
    fitted = cling.fit(
        views, K_init=1, variant=variant, seed=0,
        training=cling.TrainingOptions(
            max_iter=20, convergence_mode="slow",
            prune_warmup=999, prune_every=999,
            verbose=False,
        ),
    )
    assert fitted.K == 1
    Z = fitted.get_factors()
    assert Z.shape == (40, 1)
    assert np.all(np.isfinite(Z))
    for m, W in enumerate(fitted.get_weights()):
        assert W.shape == ((30, 20)[m], 1)
        assert np.all(np.isfinite(W))


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_single_view(variant: str) -> None:
    """The model must run cleanly with a single view (M=1)."""
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((50, 3))
    W = rng.standard_normal((25, 3)) * (rng.random((25, 3)) > 0.5)
    Y = Z @ W.T + 0.3 * rng.standard_normal((50, 25))

    fitted = cling.fit(
        [Y], K_init=8, variant=variant, seed=0,
        training=cling.TrainingOptions(
            max_iter=40, convergence_mode="slow",
            prune_warmup=10, prune_every=10,
            prune_threshold=0.01, verbose=False,
        ),
    )
    assert fitted.M == 1
    assert fitted.K >= 1
    R2 = fitted.variance_explained_per_view()
    assert R2.shape == (1,)
    assert R2[0] >= 0.7
