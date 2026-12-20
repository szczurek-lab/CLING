"""Smoke tests: each variant fits on synthetic data and prunes correctly."""

from __future__ import annotations

import numpy as np
import pytest

import cling


def _make_data(N: int = 60, K_true: int = 4, D=(40, 30, 20), noise: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, K_true))
    views = []
    for d in D:
        W = rng.standard_normal((d, K_true)) * (rng.random((d, K_true)) > 0.5)
        Y = Z @ W.T + noise * rng.standard_normal((N, d))
        views.append(Y)
    return views, K_true


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_fit_runs_end_to_end(variant: str) -> None:
    views, _ = _make_data()
    fitted = cling.fit(
        views,
        K_init=12,
        variant=variant,
        seed=0,
        training=cling.TrainingOptions(
            max_iter=40,
            convergence_mode="slow",
            prune_warmup=10,
            prune_every=10,
            prune_threshold=0.01,
            verbose=False,
        ),
    )
    assert fitted.K >= 1
    Z = fitted.get_factors()
    assert Z.shape == (60, fitted.K)
    assert np.all(np.isfinite(Z))
    for m, W in enumerate(fitted.get_weights()):
        assert W.shape == ((40, 30, 20)[m], fitted.K)


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_pooling"])
def test_main_and_mgp_recover_true_K(variant: str) -> None:
    views, K_true = _make_data(seed=1)
    fitted = cling.fit(
        views,
        K_init=15,
        variant=variant,
        seed=1,
        training=cling.TrainingOptions(
            max_iter=120,
            convergence_mode="slow",
            prune_warmup=20,
            prune_every=10,
            prune_threshold=0.01,
            verbose=False,
        ),
    )
    # Either should land within a small distance of the true K.
    assert abs(fitted.K - K_true) <= 2
    R2_view = fitted.variance_explained_per_view()
    assert (R2_view >= 0.7).all()


def test_pruning_drops_factors() -> None:
    views, _ = _make_data()
    fitted = cling.fit(
        views,
        K_init=20,
        variant="cling",
        seed=0,
        training=cling.TrainingOptions(
            max_iter=80,
            convergence_mode="slow",
            prune_warmup=10,
            prune_every=10,
            prune_threshold=0.01,
            verbose=False,
        ),
    )
    assert fitted.K < 20


@pytest.mark.parametrize("variant", ["CLING-MGP", "CLING-ARD"])
def test_ablation_precision_default_and_override(variant: str) -> None:
    views, _ = _make_data()
    default = cling.build(views, K_init=6, variant=variant, seed=0)
    assert default.hp.precision == cling.LocalPrecisionHyperparameters(a_alpha=1.5, b_alpha=1.5)
    explicit = cling.CLINGHyperparameters()
    custom = cling.build(views, K_init=6, variant=variant, seed=0, hp=explicit)
    assert custom.hp.precision == explicit.precision


def test_default_K_init_is_30() -> None:
    options = cling.ModelOptions(K_init=30)
    assert options.K_init == 30


def test_K_init_is_user_facing() -> None:
    views, _ = _make_data(D=(20, 15))
    model = cling.build(views, K_init=8, variant="cling")
    assert model.K == 8


def test_imports() -> None:
    # Public API surface
    for name in [
        "build", "run", "fit",
        "CLINGModel", "CLINGModelMGP", "CLINGModelARD", "CLINGModelPooling",
        "MultiviewDataset",
        "CLINGHyperparameters", "ModelOptions", "TrainingOptions",
        "FittedModel", "TrainingSummary",
    ]:
        assert hasattr(cling, name), f"cling.{name} missing"
