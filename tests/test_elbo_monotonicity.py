"""ELBO monotonicity tests.

Coordinate-ascent variational inference (CAVI) guarantees that the ELBO is
non-decreasing across full sweeps as long as the model structure is held
fixed (i.e. no pruning). These tests verify that property numerically for
each of the CLING variants, with and without missing data.
"""

from __future__ import annotations

import numpy as np
import pytest

import cling


def _make_views(N: int = 60, K_true: int = 4, D=(40, 30, 20),
                noise: float = 0.3, missing_frac: float = 0.0,
                seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, K_true))
    views = []
    for d in D:
        W = rng.standard_normal((d, K_true)) * (rng.random((d, K_true)) > 0.5)
        Y = Z @ W.T + noise * rng.standard_normal((N, d))
        if missing_frac > 0:
            mask = rng.random(Y.shape) < missing_frac
            Y[mask] = np.nan
        views.append(Y)
    return views


def _no_pruning_options(max_iter: int = 40) -> cling.TrainingOptions:
    """Build training options that disable pruning so CAVI's monotonicity holds.

    Uses the strictest convergence preset (``slow``) to maximise the
    chance that the run reaches ``max_iter`` rather than early-stopping.
    """
    return cling.TrainingOptions(
        max_iter=max_iter,
        convergence_mode="slow",
        # Set warmup beyond max_iter so pruning never fires.
        prune_warmup=10 * max_iter,
        prune_every=10 * max_iter,
        prune_threshold=0.0,
        verbose=False,
    )


# Small negative slack to absorb floating-point error in the ELBO sum;
# the empirical worst-case increment in our test settings is +0.4, so 1e-6
# is many orders of magnitude below the typical step.
_MONOTONIC_TOL = 1e-6


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_elbo_is_monotonic_complete_data(variant: str) -> None:
    """ELBO is non-decreasing on every full CAVI sweep with complete data."""
    views = _make_views(seed=0)
    fitted = cling.fit(
        views, K_init=10, variant=variant, seed=0,
        training=_no_pruning_options(max_iter=40),
    )
    elbo = np.asarray(fitted.training.elbo_history)
    assert elbo.size >= 2, "need at least two iterations to check monotonicity"
    diffs = np.diff(elbo)
    assert (diffs >= -_MONOTONIC_TOL).all(), (
        f"ELBO not monotonic for {variant!r}: worst step = {diffs.min():.3e}"
    )


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_elbo_is_monotonic_with_missing_data(variant: str) -> None:
    """ELBO is non-decreasing even with 20% missing-at-random entries."""
    views = _make_views(missing_frac=0.2, seed=1)
    fitted = cling.fit(
        views, K_init=10, variant=variant, seed=1,
        training=_no_pruning_options(max_iter=30),
    )
    elbo = np.asarray(fitted.training.elbo_history)
    assert elbo.size >= 2, "need at least two iterations to check monotonicity"
    diffs = np.diff(elbo)
    assert (diffs >= -_MONOTONIC_TOL).all(), (
        f"ELBO not monotonic for {variant!r} with missing data: "
        f"worst step = {diffs.min():.3e}"
    )


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_elbo_is_monotonic_with_large_K_init(variant: str) -> None:
    """ELBO stays monotonic when starting far from the true rank.

    Sequential CAVI (in particular for the multiplicative-Gamma-process
    increments ``delta``) guarantees monotonicity even when ``K_init`` is
    much larger than the true number of factors.
    """
    rng = np.random.default_rng(2)
    Z = rng.standard_normal((100, 5))
    views = []
    for d in (80, 60, 40):
        W = rng.standard_normal((d, 5)) * (rng.random((d, 5)) > 0.7)
        views.append(Z @ W.T + 0.4 * rng.standard_normal((100, d)))
    fitted = cling.fit(
        views, K_init=30, variant=variant, seed=2,
        training=_no_pruning_options(max_iter=30),
    )
    elbo = np.asarray(fitted.training.elbo_history)
    assert elbo.size >= 2, "need at least two iterations to check monotonicity"
    diffs = np.diff(elbo)
    assert (diffs >= -_MONOTONIC_TOL).all(), (
        f"ELBO not monotonic for {variant!r} with K_init=30: "
        f"worst step = {diffs.min():.3e}"
    )
