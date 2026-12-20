"""Behavioral tests for grouped fits at G > 1.

Step 5 of the group-aware iteration: locks in the *semantics* of the
group-aware path that steps 1–4 wired up. The goal isn't to retest the
plumbing (``test_api_groups`` already covers that) but to assert
observable properties of the fitted model that distinguish a
genuinely group-aware fit from one that merely accepts a ``groups``
argument and ignores it.

Behaviors covered
-----------------

``TestPruningPreservesGroupSpecificFactors``
    A factor that is loud in group 1 and silent in group 0 must
    survive R²-based pruning. The current ``find_inactive_factors``
    uses a globally-aggregated R²; the test passes because the loud
    group's contribution alone exceeds the threshold. Locks in the
    invariant for the future per-(g, m) refinement.

``TestEtaDiagnosticSemantics``
    The variational posterior ``E[η_{g, k}]`` is the per-(group,
    factor) ARD precision: high when factor k is shrunk in group g,
    low when factor k is freely expressed. The test asserts that
    ``E[η[g=0, k]] > E[η[g=1, k]]`` for the factors that the model
    has placed in group 1, which is the headline interpretability
    claim of the η parameterisation.

``TestSmallGroupStability``
    With ``N_per_group = (5, 5)`` the per-group reductions can blow
    up if anything assumes large-N behaviour. Asserts the fit
    completes, every variational moment is finite, and the ELBO
    history contains no NaN / inf entries.

``TestSparseGroupCentering``
    The dataset has a feature that is all-NaN within one group. The
    ``_center_view_per_group`` fallback (across-group mean) must keep
    the fit from propagating NaN through the residual. Asserts both
    the expected warning and a finite fit.

``TestElboMonotonicityWithEta``
    Coordinate-ascent variational inference guarantees a
    non-decreasing ELBO between prunes. The η contribution to the
    ELBO was bug-fixed in commit 6349976a (vi_a shape (G, K) rather
    than (G, 1)); this test is the regression gate that would have
    surfaced that bug independently of the IndexError in pruning.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import cling
from cling.data import CLINGDataQualityWarning

# --- helpers ----------------------------------------------------------


def _quick_opts(
    max_iter: int = 50,
    prune_threshold: float = 0.01,
) -> cling.TrainingOptions:
    """Short-converging training options used by the with-pruning tests.

    ``slow`` mode + 50 iterations is enough headroom for the toy data
    below to converge through warm-up and a few pruning passes. Tests
    that need pruning *off* use :func:`_no_pruning_opts` instead.
    """
    return cling.TrainingOptions(
        max_iter=max_iter,
        convergence_mode="slow",
        prune_warmup=10,
        prune_every=10,
        prune_threshold=prune_threshold,
        verbose=False,
    )


def _no_pruning_opts(max_iter: int = 40) -> cling.TrainingOptions:
    """Training options with pruning effectively disabled.

    Used by the ELBO-monotonicity test: CAVI guarantees a monotonic
    ELBO between prunes, so we need to disable pruning to give the
    inequality a clean check. Same trick as ``test_elbo_monotonicity``.
    """
    return cling.TrainingOptions(
        max_iter=max_iter,
        convergence_mode="slow",
        prune_warmup=10 * max_iter,
        prune_every=10 * max_iter,
        prune_threshold=0.0,
        verbose=False,
    )


def _make_grouped_signal_views(
    seed: int = 0,
    N_per_group=(50, 50),
    K_global: int = 2,
    K_specific: int = 2,
    noise: float = 0.3,
    D=(30, 20),
):
    """Two-view synthetic data with planted group-specific factors.

    Constructs a latent ``Z`` of shape ``(N, K_true)`` with
    ``K_true = K_global + K_specific`` and zeroes out the last
    ``K_specific`` columns for all samples in group 0. Every view's
    loadings draw from a standard normal, so each view sees the same
    factor structure modulo orthogonal mixing — which is the regime
    where CAVI is most likely to recover the planted *span* cleanly,
    though not necessarily the planted *basis* (see notes on
    rotational ambiguity in ``TestPruningPreservesGroupSpecificFactors``).

    Returns
    -------
    views : list of ndarray
        Two view arrays of shapes ``(N, 30)`` and ``(N, 20)``.
    labels : ndarray of str
        Length-``N`` string labels ``'group_0'`` / ``'group_1'`` —
        the canonical-order int index after the dataset's
        ``np.unique`` coercion will agree with the construction order
        because the string labels sort lexicographically the same.
    group_ix : ndarray of int
        Same as the int index the dataset will build internally.
        Returned alongside ``labels`` so tests can assert on
        per-group Z structure without re-deriving it.
    """
    rng = np.random.default_rng(seed)
    N = sum(N_per_group)
    group_ix = np.concatenate(
        [np.full(n, g, dtype=np.int64) for g, n in enumerate(N_per_group)]
    )

    K_true = K_global + K_specific
    Z_true = rng.standard_normal((N, K_true))
    # Silence the last K_specific columns in group 0.
    Z_true[group_ix == 0, K_global:] = 0.0

    views = []
    for d in D:
        W_true = rng.standard_normal((d, K_true))
        Y = Z_true @ W_true.T + noise * rng.standard_normal((N, d))
        views.append(Y)

    labels = np.array([f"group_{g}" for g in group_ix])
    return views, labels, group_ix


def _identify_group_specific_factors(
    Z: np.ndarray, group_ix: np.ndarray, ratio: float = 5.0
) -> np.ndarray:
    """Indices of factors whose group-1 variance exceeds group-0 variance.

    Used by the diagnostic tests to find which post-fit columns of Z
    correspond to the planted group-specific signal, without
    depending on the particular permutation / sign that CAVI
    converged to.

    Parameters
    ----------
    Z : ``(N, K)``
        Posterior mean factors from a fitted model.
    group_ix : ``(N,)``
        Canonical integer group index.
    ratio : float
        How many times larger the within-group-1 variance has to be
        than the within-group-0 variance for the factor to count as
        "group-specific". The default of 5 is a deliberately loose
        bar; the planted ratio is ~1e8 (zero vs unit variance) plus
        noise so anything above ~10 reliably catches the real signal
        and excludes noise-only columns.
    """
    var_g0 = np.var(Z[group_ix == 0], axis=0)
    var_g1 = np.var(Z[group_ix == 1], axis=0)
    # Add a tiny epsilon to the denominator so all-zero columns
    # produce ratio = inf rather than NaN — those are exactly the
    # columns we want to mark as group-specific.
    return np.where(var_g1 > ratio * (var_g0 + 1e-12))[0]


# --- 1. pruning preserves group-specific factors ----------------------


class TestPruningPreservesGroupSpecificFactors:
    """A factor active in one group only must not be pruned.

    The planted data has variance contributions from ``K_specific = 2``
    directions that load only in group 1. The model's
    globally-aggregated R² pruning rule keeps those contributions
    because group 1's share alone exceeds the threshold. If a future
    refactor (e.g. per-(g, m) R² with stricter ``.all`` semantics)
    were to drop them at aggregated values, this test would catch it.

    On the basis CAVI converges to
    ------------------------------
    Linear factor models are identifiable only up to an orthogonal
    rotation of Z (with the inverse rotation applied to every W).
    CAVI's update sequence has no preference for the planted basis
    over any rotation of it, so the post-fit Z columns may be a
    mixture of the planted "global" and "specific" directions. What
    is robustly preserved is the *span* — the K_true-dimensional
    subspace — and within that span, the property that at least one
    direction loads predominantly on group 1. The assertions below
    are framed on that observable invariant.
    """

    def test_group_specific_factor_survives(self) -> None:
        """At least one strongly group-specific direction survives pruning.

        With the planted K_specific = 2 group-1-only factors, CAVI
        will find at least one basis direction whose group-1 variance
        is >> group-0 variance (with the default ratio of 5). The
        other planted direction may end up mixed into a global
        factor — that is a basis choice, not a loss of signal — so
        asserting on ≥ 1 rather than ≥ K_specific is the right level
        of strictness.
        """
        views, labels, group_ix = _make_grouped_signal_views(seed=0)
        fitted = cling.fit(
            views, K_init=10, seed=0, groups=labels, training=_quick_opts(),
        )
        Z = fitted.get_factors()
        specific = _identify_group_specific_factors(Z, group_ix)
        # Diagnostic-rich failure message: if this ever regresses,
        # the per-factor (var_g0, var_g1) tuples make it easy to see
        # whether the model has lost the group-1-only signature
        # entirely or just rotated into an unfavourable basis.
        assert specific.size >= 1, (
            f"Expected >= 1 group-specific factor, found {specific.size}. "
            f"Per-factor (var_g0, var_g1): "
            f"{list(zip(np.var(Z[group_ix == 0], axis=0).round(3), np.var(Z[group_ix == 1], axis=0).round(3)))}"
        )

    def test_K_post_meets_planted_rank(self) -> None:
        """Post-fit K is at least as large as the planted true rank.

        Planted K_true = 4 (2 global + 2 specific). The model may
        end up with more (redundant copies) but shouldn't end up
        with fewer or it has lost real signal. This is the strong
        complementary check to ``test_group_specific_factor_survives``:
        if the planted span had been crushed, ``K_post`` would drop
        below 4 regardless of which basis CAVI chose.
        """
        views, labels, _ = _make_grouped_signal_views(seed=1)
        fitted = cling.fit(
            views, K_init=10, seed=1, groups=labels, training=_quick_opts(),
        )
        assert fitted.K >= 4, (
            f"K_post = {fitted.K}, expected >= 4 (planted K_true). "
            f"K_history = {fitted.training.K_history}"
        )


# --- 2. η-diagnostic semantics ----------------------------------------


class TestEtaDiagnosticSemantics:
    """``E[η_{g, k}]`` is high in the group where factor k is shrunk.

    The variational update for η is

        E[η_{g, k}] = (a_eta + N_g / 2)
                      / (b_eta + 0.5 * Σ_{n ∈ g} ⟨Z_{n, k}²⟩).

    For a factor that is silent in group 0, ``Σ ⟨Z²⟩`` is ≈ 0, the
    denominator is dominated by ``b_eta = 1e-14``, and ``E[η]`` is
    enormous — the model has shrunk the factor away in that group.
    For the same factor in group 1, ``Σ ⟨Z²⟩`` is order ``N_1``, the
    denominator is order 1, and ``E[η]`` is order 1. The asymmetry
    is the test.
    """

    def test_eta_higher_in_inactive_group(self) -> None:
        """For each group-specific factor, ``η[g=0, k] > η[g=1, k]``."""
        views, labels, group_ix = _make_grouped_signal_views(seed=0)
        fitted = cling.fit(
            views, K_init=10, seed=0, groups=labels, training=_quick_opts(),
        )

        eta = fitted.get_eta()
        assert eta is not None, "expected η to be wired at G = 2"
        assert eta.shape == (2, fitted.K)

        Z = fitted.get_factors()
        specific = _identify_group_specific_factors(Z, group_ix)
        assert specific.size >= 1, (
            "no group-specific factor detected; the test would be vacuous"
        )

        # For every factor the test identified as group-1-loaded,
        # the ARD precision must be HIGHER in the silent group (0).
        # If even one factor violates this, the diagnostic semantics
        # are broken.
        for k in specific:
            assert eta[0, k] > eta[1, k], (
                f"factor {k} is loaded in group 1 (var_g1 / var_g0 = "
                f"{np.var(Z[group_ix == 1, k]) / (np.var(Z[group_ix == 0, k]) + 1e-12):.2g}) "
                f"but η[0, {k}] = {eta[0, k]:.3e} <= η[1, {k}] = "
                f"{eta[1, k]:.3e}; expected the inverse."
            )

    def test_eta_strongly_separated(self) -> None:
        """The diagnostic gap is large, not just sign-correct.

        For the silent group, ``b_eta_post`` is dominated by the
        ``b_eta = 1e-14`` prior pseudo-count, while for the active
        group it's order ``N_1 / 2``. So the ratio should be order
        ``N_1 * 1e14``, not just slightly above 1. A strong
        separation tells us the η node is actually doing the
        shrinkage work, not just nudging.
        """
        views, labels, group_ix = _make_grouped_signal_views(seed=2)
        fitted = cling.fit(
            views, K_init=10, seed=2, groups=labels, training=_quick_opts(),
        )
        eta = fitted.get_eta()
        assert eta is not None

        Z = fitted.get_factors()
        specific = _identify_group_specific_factors(Z, group_ix)
        assert specific.size >= 1

        # At least one group-specific factor should show a η ratio
        # of 10x or more — the planted variance ratio is ~1e8 in the
        # data, but the η loop's feedback (η ↑ → vi_var ↓ → ΣE[Z²] ↓
        # → η ↑) takes several sweeps to crank up, and at 50
        # iterations we may still be a few orders of magnitude from
        # the asymptote. 10x is comfortably above noise-level η
        # fluctuations while staying well-defined for a partially-
        # converged run.
        ratios = eta[0, specific] / eta[1, specific]
        assert ratios.max() > 10.0, (
            f"max η ratio across group-specific factors = {ratios.max():.3g}; "
            f"expected >> 10 if η is genuinely doing per-group shrinkage. "
            f"All ratios: {ratios.tolist()}"
        )


# --- 3. small-group stability -----------------------------------------


class TestSmallGroupStability:
    """N_g = 5 doesn't break the per-group reductions.

    Per-group means, per-group ``N_g / 2`` in the η update, and
    per-group nan-aware centering all degrade as N_g shrinks. This
    test runs the smallest sensible case and verifies the fit
    completes with finite numbers throughout.
    """

    def test_n_per_group_5_runs_clean(self) -> None:
        """Two groups of 5 samples each: fit converges with no NaN/inf."""
        rng = np.random.default_rng(0)
        N = 10
        Z = rng.standard_normal((N, 2))
        views = [
            Z @ rng.standard_normal((d, 2)).T + 0.3 * rng.standard_normal((N, d))
            for d in (12, 8)
        ]
        labels = np.array(["a"] * 5 + ["b"] * 5)
        fitted = cling.fit(
            views, K_init=3, seed=0, groups=labels, training=_quick_opts(),
        )

        assert fitted.G == 2
        assert np.all(np.isfinite(fitted.get_factors()))
        for m, W in enumerate(fitted.get_weights()):
            assert np.all(np.isfinite(W)), f"NaN/inf in W_{m}"

        eta = fitted.get_eta()
        assert eta is not None
        assert np.all(np.isfinite(eta)), f"NaN/inf in η: {eta}"

        elbo_history = np.asarray(fitted.training.elbo_history)
        assert np.all(np.isfinite(elbo_history)), (
            f"non-finite values in ELBO history: {elbo_history}"
        )
        assert np.isfinite(fitted.training.final_elbo)


# --- 4. sparse-group centering ----------------------------------------


class TestSparseGroupCentering:
    """A feature all-NaN within one group: the centering fallback works.

    The dataset's ``_center_view_per_group`` falls back to the
    across-group mean for sparse (group, feature) cells and emits a
    ``CLINGDataQualityWarning``. Downstream, the mask drops the
    all-NaN entries from the likelihood, so the fallback affects
    only reconstruction. This test asserts the fit runs through
    that path without NaN propagation.
    """

    def test_all_nan_feature_in_one_group(self) -> None:
        rng = np.random.default_rng(0)
        N = 40
        Z = rng.standard_normal((N, 3))
        views = [
            Z @ rng.standard_normal((d, 3)).T + 0.3 * rng.standard_normal((N, d))
            for d in (25, 18)
        ]
        labels = np.array(["a"] * 20 + ["b"] * 20)

        # Feature index 5 in view 0 is observed in group 'a' but
        # entirely missing in group 'b' — the sparse-group case the
        # centering helper was built for.
        views[0][20:, 5] = np.nan

        with pytest.warns(CLINGDataQualityWarning):
            fitted = cling.fit(
                views,
                K_init=6,
                seed=0,
                groups=labels,
                training=_quick_opts(),
            )

        # The fit should still produce finite outputs everywhere
        # despite the sparse-group input. The all-NaN entries
        # themselves are dropped by the mask.
        assert np.all(np.isfinite(fitted.get_factors()))
        for m, W in enumerate(fitted.get_weights()):
            assert np.all(np.isfinite(W)), f"NaN/inf in W_{m}"
        assert np.isfinite(fitted.training.final_elbo)


# --- 5. ELBO monotonicity with η wired --------------------------------


class TestElboMonotonicityWithEta:
    """ELBO is non-decreasing between prunes with η in the model.

    CAVI guarantees monotonicity when the model structure is fixed.
    The η contribution to the ELBO involves the (G, K)-shaped Gamma
    KL plus the per-sample prior-precision contribution to Z's
    entropy / cross-term; both were bug-fixed in commits ``c0a7bb3c``
    and ``6349976a`` (the second of which fixed an η-specific
    undercounting). This test is the regression gate that would
    surface a future η-ELBO bookkeeping error independently of any
    shape-error in pruning.

    Small tolerance (``1e-6``) matches ``test_elbo_monotonicity``;
    empirically the worst observed FP error in similar setups is
    ~``1e-9``, so this is generous.
    """

    _MONOTONIC_TOL = 1e-6

    def test_elbo_monotonic_no_pruning(self) -> None:
        """Without pruning, every CAVI sweep increases the ELBO."""
        views, labels, _ = _make_grouped_signal_views(seed=0)
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            groups=labels,
            training=_no_pruning_opts(max_iter=30),
        )
        elbo = np.asarray(fitted.training.elbo_history)
        assert elbo.size >= 2
        diffs = np.diff(elbo)
        assert (diffs >= -self._MONOTONIC_TOL).all(), (
            f"ELBO not monotonic with η wired: worst step = {diffs.min():.3e}\n"
            f"history = {elbo.tolist()}"
        )


# --- 6. variant smoke ------------------------------------------------


@pytest.mark.parametrize(
    "variant", ["cling", "cling_mgp", "cling_ard", "cling_pooling"]
)
def test_grouped_fit_finite_across_variants(variant: str) -> None:
    """Every variant fits a G > 1 dataset to finite numbers.

    Looser than the per-class assertions above: just confirms the
    pipeline doesn't blow up for any of the four model families.
    Per-variant behavioral specifics (e.g. MGP-specific η
    interactions) would live in dedicated tests if they ever
    diverge from the base model.
    """
    views, labels, _ = _make_grouped_signal_views(seed=0)
    with warnings.catch_warnings():
        # Some variants emit ELBO-history warnings on toy data; not
        # interesting here.
        warnings.simplefilter("ignore")
        fitted = cling.fit(
            views,
            K_init=6,
            variant=variant,
            seed=0,
            groups=labels,
            training=_quick_opts(),
        )
    assert fitted.G == 2
    assert np.all(np.isfinite(fitted.get_factors()))
    for m, W in enumerate(fitted.get_weights()):
        assert np.all(np.isfinite(W)), f"{variant}: NaN/inf in W_{m}"
    eta = fitted.get_eta()
    assert eta is not None
    assert np.all(np.isfinite(eta)), f"{variant}: NaN/inf in η"
    assert np.isfinite(fitted.training.final_elbo)
