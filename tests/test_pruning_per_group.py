"""Per-(factor, group, view) variance-explained and the group-aware pruning rule.

Step 6 of the group-aware iteration: adds the ``(K, G, M)`` R² array
on the model and refits the pruning rule to use it. A factor is now
"inactive" iff its R² is below threshold in *every* ``(group, view)``
cell — strictly more conservative than the pre-grouping rule, which
checked only every view (with R² implicitly aggregated across groups).

Test coverage at a glance
-------------------------

``TestVarianceExplainedPerFactorViewGroupShape``
    The new method returns the correct ``(K, G, M)`` shape at G=1 and
    G>1 and clips into ``[0, 1]`` like the older R² methods.

``TestG1ByteEquivalence``
    Headline regression gate for the snapshot tests. At G=1,
    ``R2_factor_view_group[:, 0, :]`` equals
    ``R2_factor_view`` **byte-identically** (not just to within
    tolerance), so the pruning rule's decision sequence is unchanged
    on every G=1 fit. This is what keeps the 24/24 snapshot tests
    passing through this iteration.

``TestPerGroupR2PicksUpGroupSpecificFactors``
    With a planted group-1-only factor, ``R2_kgm[k, 0, :]`` is small
    while ``R2_kgm[k, 1, :]`` is large. This is the diagnostic that
    distinguishes the per-group R² method from the older aggregated
    one.

``TestFindInactiveFactorsAcceptsBothShapes``
    The shape-agnostic input contract on ``find_inactive_factors``:
    ``(K, M)`` (legacy callers) and ``(K, G, M)`` (new callers) both
    work and produce consistent masks at G=1.

``TestPruningStrictAnyCellRule``
    The "active in at least one (group, view) cell survives" semantics.
    Asserts that, for every recovered factor that genuinely carries
    group-1 signal, at least one cell of its (G, M) R² block clears
    the prune threshold — so the rule has a coherent reason to keep
    it.

``TestSaveLoadRoundtripIncludesR2Kgm``
    ``R2_factor_view_group`` survives a save→load cycle.
"""

from __future__ import annotations

import numpy as np

import cling
from cling.inference import find_inactive_factors

# --- helpers ----------------------------------------------------------


def _quick_opts(max_iter: int = 50) -> cling.TrainingOptions:
    """Short-converging training options used by the with-pruning tests.

    ``max_iter = 50`` matches the helper in ``test_groups_behavior`` and
    yields five prune passes (warmup at 10, then every 10 up to 50).
    The behavioural tests below depend on the model having time to
    clear ARD-shrunk noise factors out of ``K`` before assertions are
    evaluated; three prune passes (the default at ``max_iter = 30``)
    aren't enough on the planted-rank-4 dataset, leaving noise-floor
    factors in the ``K`` block whose Z-variance ratio happens to pass
    the group-specific heuristic. Five passes is comfortably enough.
    """
    return cling.TrainingOptions(
        max_iter=max_iter,
        convergence_mode="slow",
        prune_warmup=10,
        prune_every=10,
        prune_threshold=0.01,
        verbose=False,
    )


def _make_views(seed: int = 0, N: int = 40):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, 3))
    return [
        Z @ rng.standard_normal((d, 3)).T + 0.3 * rng.standard_normal((N, d))
        for d in (25, 18)
    ]


def _make_grouped_signal_views(
    seed: int = 0,
    N_per_group=(50, 50),
    K_global: int = 2,
    K_specific: int = 2,
    noise: float = 0.3,
    D=(30, 20),
):
    """Mirrors the helper in ``test_groups_behavior``: K_specific factors
    that are active only in group 1, K_global factors active in both.
    """
    rng = np.random.default_rng(seed)
    N = sum(N_per_group)
    group_ix = np.concatenate(
        [np.full(n, g, dtype=np.int64) for g, n in enumerate(N_per_group)]
    )
    K_true = K_global + K_specific
    Z_true = rng.standard_normal((N, K_true))
    Z_true[group_ix == 0, K_global:] = 0.0
    views = []
    for d in D:
        W_true = rng.standard_normal((d, K_true))
        Y = Z_true @ W_true.T + noise * rng.standard_normal((N, d))
        views.append(Y)
    labels = np.array([f"group_{g}" for g in group_ix])
    return views, labels, group_ix


def _identify_group_specific_factors(
    Z: np.ndarray,
    group_ix: np.ndarray,
    ratio: float = 5.0,
    absolute_floor: float = 0.01,
) -> np.ndarray:
    """Indices of factors with substantial group-1 Z-variance loading.

    A factor counts as "group-specific" when **both** conditions hold:

    1. ``var_g1 > ratio * var_g0`` — the group-1 variance is much
       larger than the group-0 variance, the relative signature of a
       group-specific direction.
    2. ``var_g1 > absolute_floor`` — the group-1 variance is well
       above the numerical noise floor. ARD-shrunk factors that have
       not yet been pruned out of ``K`` can have variances on the
       order of ``1e-10`` in *both* groups, with the ratio between
       them at noise-floor-arithmetic still satisfying condition (1)
       by a wide margin. Without the absolute floor, such noise
       factors get tagged as "group-specific" and the downstream
       assertions (R² > threshold, R² gap > 0.01) fire false alarms.

    The default ``absolute_floor = 0.01`` corresponds to ~1% of unit
    variance and cleanly separates real planted signal (Z variance
    ≈ 0.4 in the active group) from noise-floor residuals
    (≈ 1e-10).
    """
    var_g0 = np.var(Z[group_ix == 0], axis=0)
    var_g1 = np.var(Z[group_ix == 1], axis=0)
    relative = var_g1 > ratio * (var_g0 + 1e-12)
    absolute = var_g1 > absolute_floor
    return np.where(relative & absolute)[0]


# --- 1. shape ---------------------------------------------------------


class TestVarianceExplainedPerFactorViewGroupShape:
    """The new method returns ``(K, G, M)`` with values in ``[0, 1]``."""

    def test_shape_at_g1(self) -> None:
        fitted = cling.fit(
            _make_views(), K_init=5, seed=0, training=_quick_opts()
        )
        R2_kgm = fitted.variance_explained_per_factor_view_group()
        assert R2_kgm is not None
        assert R2_kgm.shape == (fitted.K, 1, fitted.M)
        assert np.all(R2_kgm >= 0.0)
        assert np.all(R2_kgm <= 1.0)

    def test_shape_at_g2(self) -> None:
        views, labels, _ = _make_grouped_signal_views()
        fitted = cling.fit(
            views, K_init=6, seed=0, groups=labels, training=_quick_opts()
        )
        R2_kgm = fitted.variance_explained_per_factor_view_group()
        assert R2_kgm is not None
        assert R2_kgm.shape == (fitted.K, 2, fitted.M)
        assert np.all(R2_kgm >= 0.0)
        assert np.all(R2_kgm <= 1.0)


# --- 2. G=1 byte equivalence -----------------------------------------


class TestG1ByteEquivalence:
    """At G=1 the new method reduces to the old one byte-identically.

    This is the regression gate for ``test_equivalence``: as long as
    the per-group R² at G=1 is the same bytes as the per-view R², the
    pruning rule makes the same decisions on the same iterations, so
    every downstream snapshot value (K, ELBO, reconstruction) stays
    bit-identical too.
    """

    def test_kgm_squeeze_equals_km(self) -> None:
        fitted = cling.fit(
            _make_views(), K_init=5, seed=0, training=_quick_opts()
        )
        R2_km = fitted.variance_explained_per_factor_view()
        R2_kgm = fitted.variance_explained_per_factor_view_group()
        assert R2_kgm is not None
        # `assert_array_equal` checks bit-identity, not just numerical
        # closeness. Anything looser would let a subtle reordering of
        # operations slip through and silently drift the snapshot
        # tests on some future CAVI iteration.
        np.testing.assert_array_equal(R2_kgm[:, 0, :], R2_km)

    def test_find_inactive_factors_kgm_matches_km(self) -> None:
        """``find_inactive_factors`` returns the same mask whether fed (K, M) or (K, 1, M)."""
        fitted = cling.fit(
            _make_views(), K_init=5, seed=0, training=_quick_opts()
        )
        R2_km = fitted.variance_explained_per_factor_view()
        R2_kgm = fitted.variance_explained_per_factor_view_group()
        assert R2_kgm is not None
        mask_old = find_inactive_factors(R2_km, threshold=0.01)
        mask_new = find_inactive_factors(R2_kgm, threshold=0.01)
        np.testing.assert_array_equal(mask_old, mask_new)


# --- 3. group-specific factor signature -------------------------------


class TestPerGroupR2PicksUpGroupSpecificFactors:
    """``R2_kgm[k, 0, m]`` is small and ``R2_kgm[k, 1, m]`` is large for a group-1-only factor."""

    def test_per_group_r2_higher_in_active_group(self) -> None:
        views, labels, group_ix = _make_grouped_signal_views(seed=0)
        fitted = cling.fit(
            views, K_init=8, seed=0, groups=labels, training=_quick_opts(),
        )
        R2_kgm = fitted.variance_explained_per_factor_view_group()
        assert R2_kgm is not None  # group-aware build always populates it.

        # Identify the genuinely group-specific recovered factors via
        # Z-variance signature. The Z-side identifier is independent
        # of the R² method being tested, so the assertion below is a
        # real cross-check rather than a tautology.
        Z = fitted.get_factors()
        specific = _identify_group_specific_factors(Z, group_ix)
        assert specific.size >= 1, (
            "no group-specific factor detected; the test would be vacuous"
        )

        for k in specific:
            # The factor is loud in group 1 and silent in group 0, so
            # its per-(group, view) R² should mirror that pattern
            # across views.
            assert R2_kgm[k, 1, :].max() > R2_kgm[k, 0, :].max() + 0.01, (
                f"factor {k} group-1 max R² = {R2_kgm[k, 1, :].max():.3f} "
                f"not meaningfully larger than group-0 max R² = "
                f"{R2_kgm[k, 0, :].max():.3f}"
            )


# --- 4. find_inactive_factors accepts both shapes --------------------


class TestFindInactiveFactorsAcceptsBothShapes:
    """The shape-agnostic input contract: works for (K, M) and (K, G, M)."""

    def test_km_shape_works(self) -> None:
        """Legacy (K, M) input still flagged correctly."""
        R2_km = np.array(
            [
                [0.005, 0.003],   # below threshold in both views → inactive
                [0.020, 0.001],   # above threshold in view 0     → active
                [0.000, 0.000],   # zero everywhere              → inactive
            ]
        )
        mask = find_inactive_factors(R2_km, threshold=0.01)
        np.testing.assert_array_equal(mask, [True, False, True])

    def test_kgm_shape_works(self) -> None:
        """(K, G, M) input flagged with the across-(group, view) rule."""
        # 3 factors × 2 groups × 2 views.
        R2_kgm = np.array(
            [
                # factor 0: inactive in every (g, m) cell.
                [[0.005, 0.003], [0.001, 0.002]],
                # factor 1: loud in (g=1, m=0) only — should SURVIVE
                # the strict any-cell-active rule.
                [[0.005, 0.003], [0.500, 0.002]],
                # factor 2: marginally loud in (g=0, m=1) only — also survives.
                [[0.005, 0.020], [0.001, 0.005]],
            ]
        )
        mask = find_inactive_factors(R2_kgm, threshold=0.01)
        np.testing.assert_array_equal(mask, [True, False, False])

    def test_kgm_with_g1_matches_squeezed_km(self) -> None:
        """At G=1, (K, 1, M) input gives same mask as the squeezed (K, M)."""
        R2_kgm = np.array(
            [
                [[0.005, 0.003]],
                [[0.020, 0.001]],
                [[0.000, 0.000]],
            ]
        )
        R2_km = R2_kgm[:, 0, :]
        m_kgm = find_inactive_factors(R2_kgm, threshold=0.01)
        m_km = find_inactive_factors(R2_km, threshold=0.01)
        np.testing.assert_array_equal(m_kgm, m_km)


# --- 5. strict any-cell-active pruning rule --------------------------


class TestPruningStrictAnyCellRule:
    """A factor active in at least one ``(group, view)`` cell must survive pruning.

    Concrete behavioural claim of the new pruning rule. The planted
    group-1-only factors live almost entirely in the ``g=1`` cells of
    the (K, G, M) R² grid; under the new "below threshold in every
    cell" rule they cannot be considered inactive, so the model
    cannot drop them during pruning.
    """

    def test_group_specific_factors_not_pruned(self) -> None:
        views, labels, group_ix = _make_grouped_signal_views(seed=0)
        fitted = cling.fit(
            views, K_init=10, seed=0, groups=labels, training=_quick_opts(),
        )
        R2_kgm = fitted.variance_explained_per_factor_view_group()
        assert R2_kgm is not None

        # Among the surviving factors, only consider those that the
        # Z-variance signature confirms are genuinely group-1-loaded;
        # noise-floor "ratio false positives" are filtered out by the
        # absolute_floor argument of the helper.
        Z = fitted.get_factors()
        specific = _identify_group_specific_factors(Z, group_ix)
        assert specific.size >= 1, "no group-specific factor detected"

        threshold = 0.01  # matches _quick_opts above
        for k in specific:
            # ``R2_kgm[k]`` is (G, M); the strict rule says the factor
            # survives iff the max over its cells is at or above the
            # threshold.
            assert R2_kgm[k].max() >= threshold, (
                f"factor {k} survived pruning yet its max per-cell R² "
                f"= {R2_kgm[k].max():.4f} is below the prune threshold "
                f"= {threshold}. New rule semantics are broken."
            )


# --- 6. save/load roundtrip ------------------------------------------


class TestSaveLoadRoundtripIncludesR2Kgm:
    """``R2_factor_view_group`` survives a save → load cycle."""

    def test_roundtrip_g2(self, tmp_path) -> None:
        views, labels, _ = _make_grouped_signal_views(seed=0)
        fitted = cling.fit(
            views, K_init=6, seed=0, groups=labels, training=_quick_opts(),
        )
        R2_live = fitted.variance_explained_per_factor_view_group()
        assert R2_live is not None

        path = fitted.save(tmp_path / "r2kgm_g2.npz")
        loaded = cling.FittedModel.load(path)
        R2_loaded = loaded.variance_explained_per_factor_view_group()
        assert R2_loaded is not None
        assert R2_loaded.shape == R2_live.shape == (fitted.K, 2, fitted.M)
        # Exact match — the array is just bytes in the .npz.
        np.testing.assert_array_equal(R2_loaded, R2_live)

    def test_roundtrip_g1(self, tmp_path) -> None:
        """Even at G=1 the (K, 1, M) array is saved and loaded."""
        fitted = cling.fit(
            _make_views(), K_init=5, seed=0, training=_quick_opts()
        )
        R2_live = fitted.variance_explained_per_factor_view_group()
        assert R2_live is not None
        assert R2_live.shape == (fitted.K, 1, fitted.M)

        path = fitted.save(tmp_path / "r2kgm_g1.npz")
        loaded = cling.FittedModel.load(path)
        R2_loaded = loaded.variance_explained_per_factor_view_group()
        assert R2_loaded is not None
        np.testing.assert_array_equal(R2_loaded, R2_live)
        # And the squeezed view still equals R2_factor_view.
        np.testing.assert_array_equal(
            R2_loaded[:, 0, :], loaded.variance_explained_per_factor_view()
        )
