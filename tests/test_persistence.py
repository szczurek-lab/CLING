"""Persistence tests: save/load roundtrip for fitted models."""

from __future__ import annotations

import numpy as np
import pytest

import cling


def _fit_small(variant: str = "cling", tmp_seed: int = 0):
    rng = np.random.default_rng(tmp_seed)
    Z = rng.standard_normal((50, 4))
    views = [
        Z @ rng.standard_normal((d, 4)).T + 0.3 * rng.standard_normal((50, d))
        for d in (30, 20)
    ]
    return cling.fit(
        views, K_init=10, variant=variant, seed=tmp_seed,
        view_names=["rna", "atac"],
        training=cling.TrainingOptions(
            max_iter=30, convergence_mode="slow",
            prune_warmup=10, prune_every=10,
            prune_threshold=0.01, verbose=False,
        ),
    )


@pytest.mark.parametrize("variant, saved_name", [
    ("cling", "CLING"),
    ("cling_mgp", "CLING-MGP"),
    ("cling_ard", "CLING-ARD"),
    ("cling_pooling", "cling_pooling"),
])
def test_save_load_roundtrip(tmp_path, variant: str, saved_name: str) -> None:
    """Saved and reloaded models expose identical factors, weights, R^2, ELBO."""
    fitted = _fit_small(variant=variant)
    path = tmp_path / f"snap_{variant}.npz"
    saved = fitted.save(path)
    assert saved.exists()

    loaded = cling.FittedModel.load(saved)

    # Metadata preserved
    assert loaded.K == fitted.K
    assert loaded.M == fitted.M
    assert loaded.N == fitted.N
    assert list(loaded.D) == list(fitted.D)
    assert loaded.model.variant == saved_name
    assert loaded.model.view_names == ("rna", "atac")

    # Numerical state preserved
    np.testing.assert_allclose(loaded.get_factors(), fitted.get_factors())
    for Wa, Wb in zip(loaded.get_weights(), fitted.get_weights()):
        np.testing.assert_allclose(Wa, Wb)
    np.testing.assert_allclose(
        loaded.variance_explained_per_view(), fitted.variance_explained_per_view()
    )
    np.testing.assert_allclose(
        loaded.variance_explained_per_factor(), fitted.variance_explained_per_factor()
    )
    np.testing.assert_allclose(
        loaded.variance_explained_per_factor_view(),
        fitted.variance_explained_per_factor_view(),
    )

    # Training trace preserved
    assert loaded.training.n_iterations == fitted.training.n_iterations
    assert abs(loaded.training.final_elbo - fitted.training.final_elbo) < 1e-9
    assert loaded.training.converged == fitted.training.converged

    # Reconstruct from snapshot
    np.testing.assert_allclose(loaded.reconstruct(0), fitted.reconstruct(0))


def test_save_appends_npz_suffix(tmp_path) -> None:
    """If the path lacks ``.npz``, the suffix is added."""
    fitted = _fit_small()
    saved = fitted.save(tmp_path / "snapshot")
    assert saved.suffix == ".npz"
    assert saved.exists()


def test_view_names_propagate(tmp_path) -> None:
    """``view_names`` are exposed on the live model and survive a save/load round trip."""
    import numpy as np
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((40, 3))
    views = [
        Z @ rng.standard_normal((d, 3)).T + 0.3 * rng.standard_normal((40, d))
        for d in (30, 20)
    ]
    fitted = cling.fit(
        views, K_init=8, variant="cling", seed=0,
        view_names=["rna", "atac"],
        training=cling.TrainingOptions(max_iter=20, verbose=False),
    )
    assert fitted.view_names == ("rna", "atac")

    path = fitted.save(tmp_path / "vn.npz")
    loaded = cling.FittedModel.load(path)
    assert loaded.view_names == ("rna", "atac")


def test_view_names_default_when_unset() -> None:
    """If the user does not supply ``view_names``, sensible defaults are used."""
    import numpy as np
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((40, 3))
    views = [
        Z @ rng.standard_normal((d, 3)).T + 0.3 * rng.standard_normal((40, d))
        for d in (30, 20)
    ]
    fitted = cling.fit(
        views, K_init=8, variant="cling", seed=0,
        training=cling.TrainingOptions(max_iter=20, verbose=False),
    )
    assert fitted.view_names == ("view_0", "view_1")
