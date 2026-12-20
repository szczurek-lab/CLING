"""Tests for the canonical CLING model (factor-specific ``phi^m_{d,k}``).

The canonical ``variant="cling"`` model uses the :class:`PhiDK` node, whose
local scale carries a ``K`` axis. These tests verify:

1. PhiDK arrays carry a ``(D_m, K)`` shape and stay in lock-step with
   ``alpha`` under pruning.
2. The pooled variant (``variant="cling_pooling"``), whose ``Alpha`` takes
   the 1-D shared-``phi`` code path, stays numerically deterministic
   (regression guard for the ``Alpha`` broadcast logic shared by both
   variants).
3. End-to-end smoke: ``cling`` recovers the true rank on a simple synthetic
   problem, produces non-degenerate factors / loadings, and is distinct
   from the pooled variant.
"""

from __future__ import annotations

import numpy as np
import pytest

import cling
from cling.nodes import PhiDK


def _two_view_data(N: int = 60, K_true: int = 4, D=(40, 30),
                   noise: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, K_true))
    return [
        Z @ (rng.standard_normal((d, K_true)) * (rng.random((d, K_true)) > 0.5)).T
        + noise * rng.standard_normal((N, d))
        for d in D
    ]


def _fast_options(max_iter: int = 40, prune: bool = True) -> cling.TrainingOptions:
    if prune:
        return cling.TrainingOptions(
            max_iter=max_iter, convergence_mode="slow",
            prune_warmup=10, prune_every=10, prune_threshold=0.01,
            verbose=False,
        )
    return cling.TrainingOptions(
        max_iter=max_iter, convergence_mode="slow",
        prune_warmup=10 * max_iter, prune_every=10 * max_iter,
        prune_threshold=0.0, verbose=False,
    )


def test_cling_phi_arrays_are_factor_indexed() -> None:
    """After building, every canonical-CLING phi array carries a (D_m, K) shape."""
    views = _two_view_data()
    K_init = 12
    model = cling.build(views, K_init=K_init, variant="cling", seed=0)
    assert isinstance(model, cling.CLINGModel)
    for m, phi in enumerate(model.phi):
        assert isinstance(phi, PhiDK)
        assert phi.vi_a_phi.shape == (views[m].shape[1], K_init)
        assert phi.vi_b_phi.shape == (views[m].shape[1], K_init)
        assert phi.E_phi.shape == (views[m].shape[1], K_init)
        assert phi.E_log_phi.shape == (views[m].shape[1], K_init)


def test_cling_prunes_phi_in_lockstep_with_alpha() -> None:
    """After pruning, ``phi`` and ``alpha`` must agree on the K axis."""
    views = _two_view_data()
    fitted = cling.fit(
        views, K_init=20, variant="cling", seed=0,
        training=_fast_options(max_iter=60, prune=True),
    )
    # Pruning should have fired at least once.
    assert fitted.K < 20
    # Live model is held by the FittedModel.
    live = fitted.model
    for m in range(live.M):
        K_phi = live.phi[m].vi_a_phi.shape[1]
        K_alpha = live.alpha[m].vi_a.shape[1]
        K_delta = live.delta[m].vi_a.shape[0]
        assert K_phi == K_alpha == K_delta == live.K, (
            f"view {m}: K_phi={K_phi}, K_alpha={K_alpha}, K_delta={K_delta}, "
            f"model.K={live.K}"
        )


def test_cling_recovers_true_K() -> None:
    """End-to-end smoke: cling lands near the true rank."""
    K_true = 4
    views = _two_view_data(K_true=K_true, seed=1)
    fitted = cling.fit(
        views, K_init=15, variant="cling", seed=1,
        training=cling.TrainingOptions(
            max_iter=120, convergence_mode="slow",
            prune_warmup=20, prune_every=10,
            prune_threshold=0.01, verbose=False,
        ),
    )
    assert abs(fitted.K - K_true) <= 2
    R2 = fitted.variance_explained_per_view()
    assert (R2 >= 0.7).all()


def test_pooling_shared_phi_path_is_preserved() -> None:
    """Regression guard for the pooled variant's shared-phi (1-D ``phi^m_d``)
    path: it must stay numerically deterministic.

    We build two ``cling_pooling`` models with the same data and seed; their
    ELBO histories must agree exactly. This catches any accidental shape
    change in ``Alpha._rate_offset`` or ``Alpha.elbo`` for the 1-D
    (shared-phi) case that the pooled variant exercises.
    """
    views = _two_view_data(seed=42)
    fitted_a = cling.fit(
        views, K_init=10, variant="cling_pooling", seed=42,
        training=_fast_options(max_iter=20, prune=False),
    )
    fitted_b = cling.fit(
        views, K_init=10, variant="cling_pooling", seed=42,
        training=_fast_options(max_iter=20, prune=False),
    )
    elbo_a = np.asarray(fitted_a.training.elbo_history)
    elbo_b = np.asarray(fitted_b.training.elbo_history)
    np.testing.assert_allclose(elbo_a, elbo_b, rtol=0, atol=0)


def test_cling_distinct_from_pooling() -> None:
    """Canonical ``cling`` (phi^m_{d,k}) should produce a different ELBO trace
    than ``cling_pooling`` (shared phi^m_d) on the same data, confirming the
    two variants are not silently aliased.
    """
    views = _two_view_data(seed=7)
    fit_cling = cling.fit(
        views, K_init=10, variant="cling", seed=7,
        training=_fast_options(max_iter=15, prune=False),
    )
    fit_pooling = cling.fit(
        views, K_init=10, variant="cling_pooling", seed=7,
        training=_fast_options(max_iter=15, prune=False),
    )
    e_cling = np.asarray(fit_cling.training.elbo_history)
    e_pooling = np.asarray(fit_pooling.training.elbo_history)
    # Final ELBOs should not be bit-identical (different model).
    assert not np.allclose(e_cling, e_pooling, atol=1e-6), (
        "cling produced an ELBO trace identical to cling_pooling; "
        "the variants may not be wired correctly."
    )


@pytest.mark.parametrize("K_init", [1, 5, 20])
def test_cling_handles_extremal_K_init(K_init: int) -> None:
    """Canonical CLING builds and runs cleanly at small and large K_init."""
    views = _two_view_data(seed=0)
    fitted = cling.fit(
        views, K_init=K_init, variant="cling", seed=0,
        training=_fast_options(max_iter=15, prune=False),
    )
    Z = fitted.get_factors()
    assert Z.shape[1] == K_init
    assert np.all(np.isfinite(Z))
    for W in fitted.get_weights():
        assert W.shape[1] == K_init
        assert np.all(np.isfinite(W))
