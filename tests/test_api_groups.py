"""Tests for the group-aware API surface threaded through ``build`` and ``fit``.

Step 4 of the group-aware iteration: ``groups``, ``center_groups``, and
``ard_factors`` are accepted as keyword-only arguments on
:func:`cling.build` and :func:`cling.fit`. The resolved values plus the
η posterior parameters are recorded on the returned
:class:`cling.FittedModel`, survive a save / load round trip, and can
drive a faithful refit from saved metadata.

Test coverage at a glance
-------------------------

``TestApiBackwardCompat``
    The headline regression gate: calling ``cling.fit`` with no
    group-aware arguments produces output bit-identical to step 3's
    behaviour (same Z, W, ELBO).

``TestArdFactorsResolution``
    ``ard_factors=None`` resolves to ``True`` iff the dataset has
    ``G > 1``; user overrides in either direction are honoured.

``TestGroupedFitMetadata``
    A grouped fit populates the new ``FittedModel`` fields (``groups``,
    ``center_groups``, ``ard_factors``, ``G``, ``group_names``) with
    the resolved values, and the η posterior is reachable via
    :meth:`FittedModel.get_eta`.

``TestGroupedSaveLoadRoundtrip``
    All step-4 fields and the η posterior arrays survive a save / load
    round trip.

``TestArdFactorsAblationAtG1``
    ``ard_factors=True`` at ``G = 1`` is a valid single-group ARD
    ablation — the fit runs, η is constructed, and the diagnostic is
    accessible.

``TestArchiveDrivenReproducibilityGrouped``
    Replaying a grouped fit from saved metadata recovers the same
    factors and weights bit-identically (modulo BLAS determinism).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import cling

# --- helpers ----------------------------------------------------------


def _quick_opts() -> cling.TrainingOptions:
    """Short-converging training options used by every test in this file.

    ``slow`` mode + low ``max_iter`` is the same recipe used by the
    other persistence / metadata tests in this suite; it converges
    deterministically on the toy data below without long runtimes.
    """
    return cling.TrainingOptions(
        max_iter=25,
        convergence_mode="slow",
        prune_warmup=10,
        prune_every=10,
        prune_threshold=0.01,
        verbose=False,
    )


def _make_views(seed: int = 0, N: int = 40):
    """Two-view synthetic data with mild signal and Gaussian noise."""
    rng = np.random.default_rng(seed)
    Z_true = rng.standard_normal((N, 3))
    return [
        Z_true @ rng.standard_normal((d, 3)).T + 0.3 * rng.standard_normal((N, d))
        for d in (25, 18)
    ]


def _make_grouped_views(seed: int = 0, N_per_group=(20, 22)):
    """Two-view synthetic data plus a group label for every sample.

    The groups are *not* baked into the simulated Z, so any factor we
    learn should be roughly group-invariant. We just need the labels
    to drive group-aware code paths; the actual within-group structure
    isn't being asserted on here (see the dedicated η-diagnostic test
    deferred to a later step).
    """
    N = sum(N_per_group)
    views = _make_views(seed=seed, N=N)
    labels = np.concatenate(
        [np.full(n, f"group_{g}") for g, n in enumerate(N_per_group)]
    )
    return views, labels


# --- backward compatibility -------------------------------------------


class TestApiBackwardCompat:
    """``cling.fit`` without group-aware kwargs reproduces step 3 exactly.

    This is the same regression gate as ``test_equivalence.py``, but
    exercised through the public ``cling.fit`` surface to confirm the
    step-4 plumbing didn't shift any defaults.
    """

    def test_default_call_unchanged_factors(self) -> None:
        """Two ``cling.fit`` calls with no group kwargs produce identical Z.

        Calling twice with the same seed proves the API path is
        deterministic; with no ``groups`` argument we go through the
        ``G = 1`` / ``ard_factors=False`` branch, which is the same
        code path step 3 sealed off as bit-identical to step 2.
        """
        views = _make_views(seed=0)
        a = cling.fit(views, K_init=8, seed=42, training=_quick_opts())
        b = cling.fit(views, K_init=8, seed=42, training=_quick_opts())
        np.testing.assert_array_equal(a.get_factors(), b.get_factors())
        for Wa, Wb in zip(a.get_weights(), b.get_weights()):
            np.testing.assert_array_equal(Wa, Wb)
        assert a.training.final_elbo == b.training.final_elbo

    def test_default_fit_resolves_ard_factors_false(self) -> None:
        """At ``G = 1`` with no override, the resolved ``ard_factors`` is False."""
        fitted = cling.fit(
            _make_views(), K_init=8, seed=0, training=_quick_opts()
        )
        assert fitted.G == 1
        assert fitted.ard_factors is False
        assert fitted.groups is None
        assert fitted.center_groups is True  # MOFA+-aligned default
        assert fitted.group_names is None    # G=1 hides the placeholder
        assert fitted.get_eta() is None      # no η node constructed


# --- ard_factors resolution -------------------------------------------


class TestArdFactorsResolution:
    """``ard_factors=None`` (auto) is ``True`` iff ``G > 1``."""

    def test_auto_at_g1_resolves_false(self) -> None:
        fitted = cling.fit(
            _make_views(),
            K_init=6,
            seed=0,
            ard_factors=None,
            training=_quick_opts(),
        )
        assert fitted.ard_factors is False
        assert fitted.get_eta() is None

    def test_auto_at_g2_resolves_true(self) -> None:
        views, labels = _make_grouped_views()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            groups=labels,
            ard_factors=None,
            training=_quick_opts(),
        )
        assert fitted.G == 2
        assert fitted.ard_factors is True
        eta = fitted.get_eta()
        assert eta is not None
        assert eta.shape == (2, fitted.K)
        assert np.all(np.isfinite(eta))

    def test_force_true_at_g1(self) -> None:
        """Single-group ARD ablation: ``ard_factors=True`` at ``G = 1`` is allowed."""
        fitted = cling.fit(
            _make_views(),
            K_init=6,
            seed=0,
            ard_factors=True,
            training=_quick_opts(),
        )
        assert fitted.G == 1
        assert fitted.ard_factors is True
        eta = fitted.get_eta()
        assert eta is not None
        assert eta.shape == (1, fitted.K)

    def test_force_false_at_g2(self) -> None:
        """User can disable η even with multiple groups."""
        views, labels = _make_grouped_views()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            groups=labels,
            ard_factors=False,
            training=_quick_opts(),
        )
        assert fitted.G == 2
        assert fitted.ard_factors is False
        assert fitted.get_eta() is None


# --- grouped fit populates metadata -----------------------------------


class TestGroupedFitMetadata:
    """A grouped fit fills in the new ``FittedModel`` fields end-to-end."""

    def test_grouped_fields_populated(self) -> None:
        views, labels = _make_grouped_views()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            groups=labels,
            training=_quick_opts(),
        )
        # Resolved values, not user inputs.
        assert fitted.G == 2
        assert fitted.center_groups is True
        assert fitted.ard_factors is True
        # Group label storage. We can't compare to the raw numpy
        # array directly because results.py canonicalises to a tuple
        # of strings, but the membership / length should match.
        assert fitted.groups is not None
        assert len(fitted.groups) == len(labels)
        assert set(fitted.groups) == {"group_0", "group_1"}
        # Canonical group names.
        assert fitted.group_names == ("group_0", "group_1")

    def test_grouped_fit_center_groups_off_recorded(self) -> None:
        """User-provided ``center_groups=False`` is honoured and recorded."""
        views, labels = _make_grouped_views()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            groups=labels,
            center_groups=False,
            training=_quick_opts(),
        )
        assert fitted.center_groups is False
        # Even with global centering, η is still wired at G > 1.
        assert fitted.ard_factors is True


# --- save / load roundtrip --------------------------------------------


class TestGroupedSaveLoadRoundtrip:
    """All step-4 fields survive ``FittedModel.save`` → ``FittedModel.load``."""

    def _fit_grouped(self):
        views, labels = _make_grouped_views()
        return cling.fit(
            views,
            K_init=6,
            seed=42,
            groups=labels,
            training=_quick_opts(),
        )

    def test_metadata_roundtrip(self, tmp_path) -> None:
        fitted = self._fit_grouped()
        path = fitted.save(tmp_path / "grouped.npz")
        loaded = cling.FittedModel.load(path)

        assert loaded.G == fitted.G == 2
        assert loaded.center_groups is True
        assert loaded.ard_factors is True
        assert loaded.group_names == fitted.group_names
        assert loaded.groups == fitted.groups

    def test_eta_posterior_roundtrip(self, tmp_path) -> None:
        """E[η] computed from the loaded vi_a, vi_b matches the live model exactly."""
        fitted = self._fit_grouped()
        eta_live = fitted.get_eta()
        assert eta_live is not None

        path = fitted.save(tmp_path / "grouped_eta.npz")
        loaded = cling.FittedModel.load(path)
        eta_loaded = loaded.get_eta()
        assert eta_loaded is not None
        assert eta_loaded.shape == eta_live.shape
        np.testing.assert_allclose(eta_loaded, eta_live)

    def test_eta_arrays_present_in_archive(self, tmp_path) -> None:
        """``eta_vi_a`` and ``eta_vi_b`` arrays are persisted alongside the metadata."""
        fitted = self._fit_grouped()
        path = fitted.save(tmp_path / "grouped_arrays.npz")
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            assert "eta_vi_a" in files
            assert "eta_vi_b" in files
            assert "group_ix" in files
            # Shapes line up with the loaded snapshot.
            assert data["eta_vi_a"].shape == (fitted.G, fitted.K)
            assert data["eta_vi_b"].shape == (fitted.G, fitted.K)
            assert data["group_ix"].shape == (fitted.N,)

    def test_g1_archive_omits_group_arrays(self, tmp_path) -> None:
        """At ``G = 1`` no group / η arrays are saved (they'd be all-zero anyway)."""
        fitted = cling.fit(
            _make_views(), K_init=6, seed=0, training=_quick_opts()
        )
        path = fitted.save(tmp_path / "ungrouped.npz")
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            assert "group_ix" not in files
            assert "eta_vi_a" not in files
            assert "eta_vi_b" not in files

    def test_latent_ard_hp_roundtrip(self, tmp_path) -> None:
        """The ``LatentARDHyperparameters`` sub-bundle survives the round trip.

        Regression for a latent step-3 bug: ``_hp_from_dict`` previously
        didn't read the new ``latent_ard`` key, so loaded archives lost
        the prior values.
        """
        hp = cling.CLINGHyperparameters(
            latent_ard=cling.LatentARDHyperparameters(a_eta=1e-3, b_eta=1e-3),
        )
        views, labels = _make_grouped_views()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            groups=labels,
            hp=hp,
            training=_quick_opts(),
        )
        path = fitted.save(tmp_path / "latent_ard.npz")
        loaded = cling.FittedModel.load(path)
        assert loaded.hp is not None
        assert loaded.hp.latent_ard.a_eta == 1e-3
        assert loaded.hp.latent_ard.b_eta == 1e-3
        # And the full bundle round-trips equal.
        assert loaded.hp == hp


# --- ablation: ARD at G=1 ---------------------------------------------


class TestArdFactorsAblationAtG1:
    """``ard_factors=True`` at ``G = 1`` is a supported ablation, not an error."""

    def test_fit_runs_and_records_resolved_value(self) -> None:
        fitted = cling.fit(
            _make_views(),
            K_init=6,
            seed=0,
            ard_factors=True,
            training=_quick_opts(),
        )
        assert fitted.ard_factors is True
        assert fitted.G == 1
        eta = fitted.get_eta()
        assert eta is not None
        assert eta.shape == (1, fitted.K)

    def test_saved_archive_reflects_g1_ard(self, tmp_path) -> None:
        fitted = cling.fit(
            _make_views(),
            K_init=6,
            seed=0,
            ard_factors=True,
            training=_quick_opts(),
        )
        path = fitted.save(tmp_path / "g1_ard.npz")
        # At G = 1 we skip the group_ix array entirely (it'd be all
        # zeros), but eta_vi_a / eta_vi_b are still written.
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            assert "eta_vi_a" in files
            assert "eta_vi_b" in files
            assert "group_ix" not in files
            md = json.loads(str(data["metadata_json"]))
            assert md["ard_factors"] is True
            assert md["G"] == 1


# --- archive-driven reproducibility for grouped fits ------------------


class TestArchiveDrivenReproducibilityGrouped:
    """Saved metadata is sufficient to refit a grouped run to bit equality."""

    def test_replay_recovers_factors(self, tmp_path) -> None:
        views, labels = _make_grouped_views()
        original = cling.fit(
            views,
            K_init=6,
            seed=42,
            groups=labels,
            training=_quick_opts(),
        )
        path = original.save(tmp_path / "replay.npz")
        loaded = cling.FittedModel.load(path)

        # The replay path uses the *resolved* ard_factors from the
        # archive (True) rather than relying on the auto rule, which
        # makes the assertion below independent of any future change
        # to the auto-resolution semantics.
        assert loaded.seed is not None
        assert loaded.training_options is not None
        replay = cling.fit(
            views,
            K_init=loaded.K_init,
            seed=loaded.seed,
            init_mode=loaded.init_mode,
            hp=loaded.hp,
            groups=labels,
            center_groups=loaded.center_groups,
            ard_factors=loaded.ard_factors,
            training=loaded.training_options,
        )

        assert replay.K == original.K
        assert replay.G == original.G
        assert replay.ard_factors == original.ard_factors
        np.testing.assert_allclose(replay.get_factors(), original.get_factors())
        for Wa, Wb in zip(replay.get_weights(), original.get_weights()):
            np.testing.assert_allclose(Wa, Wb)

        # The η posterior should also match, since the inputs are
        # identical and the CAVI updates are deterministic.
        eta_orig = original.get_eta()
        eta_replay = replay.get_eta()
        assert eta_orig is not None and eta_replay is not None
        np.testing.assert_allclose(eta_replay, eta_orig)


# --- variant coverage --------------------------------------------------


@pytest.mark.parametrize("variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"])
def test_all_variants_accept_groups(tmp_path, variant: str) -> None:
    """Every variant runs through the group-aware API surface and persists cleanly.

    This is the broad smoke test for the four model variants: we don't
    assert on the numerical content (each variant has its own
    convergence path), only that the API plumbing — building, fitting,
    saving, loading the η posterior — works end-to-end.
    """
    views, labels = _make_grouped_views()
    fitted = cling.fit(
        views,
        K_init=4,
        variant=variant,
        seed=0,
        groups=labels,
        training=_quick_opts(),
    )
    assert fitted.G == 2
    assert fitted.ard_factors is True
    eta = fitted.get_eta()
    assert eta is not None
    assert eta.shape == (2, fitted.K)

    path = fitted.save(tmp_path / f"variant_{variant}.npz")
    loaded = cling.FittedModel.load(path)
    assert loaded.G == 2
    assert loaded.ard_factors is True
    eta_loaded = loaded.get_eta()
    assert eta_loaded is not None
    np.testing.assert_allclose(eta_loaded, eta)
