"""Tests for the reproducibility metadata saved on every fitted model.

T2.3 added five reproducibility fields to :class:`FittedModel` — ``seed``
(was already in the dataclass but not plumbed by ``cling.fit``),
``K_init``, ``init_mode``, ``training_options``, and ``hp`` — plus a
library-version / timestamp block in the saved metadata blob. These
tests verify the round-trip and the end-to-end reproducibility claim
that falls out of it: a saved archive contains enough information to
rerun the original fit from scratch and recover the same factors.
"""

from __future__ import annotations

import numpy as np
import pytest

import cling
from cling.config import (
    CLINGHyperparameters,
    LocalPrecisionHyperparameters,
    NoiseHyperparameters,
    ShrinkageHyperparameters,
)


def _make_views(seed: int = 0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((40, 3))
    return [
        Z @ rng.standard_normal((d, 3)).T + 0.3 * rng.standard_normal((40, d))
        for d in (25, 18)
    ]


def _quick_options(**overrides) -> cling.TrainingOptions:
    defaults = dict(
        max_iter=25,
        convergence_mode="slow",
        prune_warmup=10,
        prune_every=10,
        prune_threshold=0.01,
        verbose=False,
    )
    defaults.update(overrides)
    return cling.TrainingOptions(**defaults)


# --- live-model side: ``fit`` populates the new fields ------------------


class TestFitPopulatesMetadata:
    """After ``cling.fit`` the returned ``FittedModel`` carries metadata."""

    @pytest.mark.parametrize(
        "n_samples,rate,reference,reference_iter,warmup",
        [(999, 2.5, "first", None, 250),
         (1000, 2.5, "warmup_frac", 3, 150),
         (1001, 1.0, "warmup_frac", 3, 150)],
    )
    def test_sample_size_defaults(self, n_samples, rate, reference, reference_iter, warmup):
        rng = np.random.default_rng(42)
        views = [rng.normal(size=(n_samples, d)) for d in (4, 5)]
        fitted = cling.fit(views, K_init=2, seed=42, max_iter=1)
        assert fitted.hp.shrinkage == ShrinkageHyperparameters(a1=3, a2=3, b1=rate, b2=rate)
        assert fitted.hp.precision == LocalPrecisionHyperparameters()
        assert fitted.training_options.convergence_ref == reference
        assert fitted.training_options.convergence_ref_iter == reference_iter
        assert fitted.training_options.prune_warmup == warmup

    def test_seed_plumbed(self) -> None:
        """Regression test: ``fit(seed=42)`` was previously dropped on the floor."""
        fitted = cling.fit(
            _make_views(), K_init=8, seed=42, training=_quick_options(),
        )
        assert fitted.seed == 42

    def test_K_init_plumbed(self) -> None:
        fitted = cling.fit(
            _make_views(), K_init=8, seed=0, training=_quick_options(),
        )
        assert fitted.K_init == 8

    def test_init_mode_plumbed(self) -> None:
        fitted = cling.fit(
            _make_views(),
            K_init=8,
            seed=0,
            init_mode="random",
            training=_quick_options(),
        )
        assert fitted.init_mode == "random"

    def test_training_options_plumbed(self) -> None:
        opts = _quick_options(max_iter=15, prune_warmup=5)
        fitted = cling.fit(_make_views(), K_init=8, seed=0, training=opts)
        assert fitted.training_options == opts

    def test_hp_plumbed(self) -> None:
        """Non-default hyperparameters survive on the live model."""
        hp = CLINGHyperparameters(
            shrinkage=ShrinkageHyperparameters(a1=2.5, b1=0.5, a2=4.0, b2=2.0),
            precision=LocalPrecisionHyperparameters(
                a_alpha=0.7, b_alpha=2.0, a_phi=0.3, b_phi=1.5
            ),
            noise=NoiseHyperparameters(a_tau=1e-2, b_tau=1e-2),
        )
        fitted = cling.fit(
            _make_views(), K_init=8, seed=0, hp=hp, training=_quick_options(),
        )
        assert fitted.hp == hp


# --- archive side: save/load round-trip preserves everything -----------


class TestSaveLoadMetadata:
    """All reproducibility fields survive a save → load round trip."""

    def _fit_and_roundtrip(self, tmp_path, **fit_kwargs):
        opts = _quick_options()
        fitted = cling.fit(
            _make_views(), K_init=8, seed=42, training=opts, **fit_kwargs,
        )
        path = fitted.save(tmp_path / "snapshot.npz")
        loaded = cling.FittedModel.load(path)
        return fitted, loaded

    def test_seed_roundtrip(self, tmp_path) -> None:
        fitted, loaded = self._fit_and_roundtrip(tmp_path)
        assert loaded.seed == fitted.seed == 42

    def test_K_init_roundtrip(self, tmp_path) -> None:
        fitted, loaded = self._fit_and_roundtrip(tmp_path)
        assert loaded.K_init == fitted.K_init == 8

    def test_init_mode_roundtrip(self, tmp_path) -> None:
        fitted, loaded = self._fit_and_roundtrip(tmp_path, init_mode="random")
        assert loaded.init_mode == fitted.init_mode == "random"

    def test_training_options_roundtrip(self, tmp_path) -> None:
        fitted, loaded = self._fit_and_roundtrip(tmp_path)
        assert loaded.training_options == fitted.training_options

    def test_hp_roundtrip_default(self, tmp_path) -> None:
        """Default hyperparameters survive the round trip exactly."""
        fitted, loaded = self._fit_and_roundtrip(tmp_path)
        assert loaded.hp == fitted.hp

    def test_hp_roundtrip_custom(self, tmp_path) -> None:
        """Custom (non-default) hyperparameters also survive exactly."""
        hp = CLINGHyperparameters(
            shrinkage=ShrinkageHyperparameters(a1=2.5, b1=0.5, a2=4.0, b2=2.0),
            precision=LocalPrecisionHyperparameters(
                a_alpha=0.7, b_alpha=2.0, a_phi=0.3, b_phi=1.5
            ),
            noise=NoiseHyperparameters(a_tau=1e-2, b_tau=1e-2),
        )
        fitted, loaded = self._fit_and_roundtrip(tmp_path, hp=hp)
        assert loaded.hp == hp


# --- end-to-end reproducibility ----------------------------------------


class TestArchiveDrivenReproducibility:
    """The saved metadata is sufficient to reproduce the original fit."""

    @pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard"])
    def test_reproduce_from_saved_metadata(self, tmp_path, variant: str) -> None:
        """Load a saved archive's metadata, refit, and recover identical Z.

        This is the headline reproducibility claim of T2.3: if you save
        a fit, the resulting archive contains enough information — seed,
        K_init, init_mode, training_options, hp — to rerun the original
        fit deterministically on the same machine.
        """
        views = _make_views()
        original = cling.fit(
            views,
            K_init=8,
            variant=variant,
            seed=42,
            init_mode="random",
            training=_quick_options(),
        )
        path = original.save(tmp_path / f"rep_{variant}.npz")
        loaded = cling.FittedModel.load(path)

        # Now reproduce from the metadata that came back off disk.
        assert loaded.seed is not None
        assert loaded.training_options is not None
        replay = cling.fit(
            views,
            K_init=loaded.K_init,
            variant=variant,
            seed=loaded.seed,
            init_mode=loaded.init_mode,
            hp=loaded.hp,
            training=loaded.training_options,
        )

        assert replay.K == original.K
        np.testing.assert_allclose(replay.get_factors(), original.get_factors())
        for Wa, Wb in zip(replay.get_weights(), original.get_weights()):
            np.testing.assert_allclose(Wa, Wb)


# --- environment fingerprint -------------------------------------------


class TestEnvironmentFingerprint:
    """The saved file records which library versions produced it.

    These tests poke at the JSON metadata blob directly, not via the
    FittedModel API, since the version stamps are an audit-trail
    feature rather than a programmatic field.
    """

    def _saved_metadata(self, tmp_path) -> dict:
        import json

        fitted = cling.fit(
            _make_views(), K_init=8, seed=0, training=_quick_options(),
        )
        path = fitted.save(tmp_path / "env.npz")
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["metadata_json"]))

    def test_library_versions_present(self, tmp_path) -> None:
        md = self._saved_metadata(tmp_path)
        assert "library_versions" in md
        versions = md["library_versions"]
        for key in ("cling", "numpy", "scipy", "python"):
            assert key in versions
        # cling and numpy must always be installed in this environment.
        assert versions["cling"] is not None
        assert versions["numpy"] is not None

    def test_saved_at_is_iso8601(self, tmp_path) -> None:
        from datetime import datetime

        md = self._saved_metadata(tmp_path)
        assert "saved_at" in md
        # ``fromisoformat`` raises ValueError on malformed input, which
        # is exactly the failure mode this guards against.
        datetime.fromisoformat(md["saved_at"])
