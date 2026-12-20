"""Factor-pruning helpers.

The pruning rule mirrors the convention used by mofapy2 and mofa-clustering:
at each pruning step, the single factor with the smallest maximum-over-cells
R² is dropped if that R² is below the threshold in every cell of the
``(group, view)`` grid. The model is never pruned below ``min_factors``.

A ``threshold`` of ``None`` disables pruning entirely (see
:func:`prune_inactive_factors`), mirroring mofapy2's ``dropR2=None`` default
under which no variance-explained factor dropping is performed.

At ``G = 1`` the "cell" axis collapses to "view" and the rule is exactly
the per-view rule that pre-grouping CLING used; the implementation is
designed so the G == 1 path is bit-identical to that earlier rule (see
``_CLINGModelBase.variance_explained_per_factor_view_group``).

At ``G > 1`` the per-(group, view) rule is strictly more conservative
than a globally-aggregated R²: a factor that loads strongly within a
single group survives even when its joint R² (averaged over all groups)
is small. This is the right semantics for grouped factor analysis,
where a group-specific factor is genuinely informative and should not
be pruned just because it explains nothing in the other groups.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..utils import R2_EPS


def find_inactive_factors(R2: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask flagging inactive factors.

    A factor is inactive when its R² is below ``threshold`` in every
    cell of the input array along the non-factor axes. The input can
    be either:

    * Shape ``(K, M)`` — per-(factor, view) R², the pre-grouping shape.
    * Shape ``(K, G, M)`` — per-(factor, group, view) R², the
      group-aware shape.

    Both are handled uniformly by collapsing all axes after the factor
    axis via ``reshape(K, -1)``. At ``G = 1`` the two shapes produce
    bit-identical boolean masks because ``R2_kgm[:, 0, :]`` equals
    ``R2_km`` at the byte level (the ``G == 1`` fast path in
    ``_per_view_gain_and_denom_per_group`` reuses the single-group
    computation directly).

    Parameters
    ----------
    R2 : array
        Explained-variance array with the factor index as axis 0 and
        any number of trailing axes.
    threshold : float
        Activity threshold; a cell is "inactive" iff its R² is strictly
        below this value. Must be a real number here — the ``None``
        ("no pruning") case is handled one level up in
        :func:`prune_inactive_factors`, which never calls this helper
        when pruning is disabled.

    Returns
    -------
    np.ndarray of bool with shape ``(K,)``: ``True`` where a factor is
    inactive in every cell.
    """
    R2 = np.asarray(R2)
    K = R2.shape[0]
    return np.asarray((R2.reshape(K, -1) < float(threshold)).all(axis=1))


def prune_inactive_factors(
    model,
    threshold: Optional[float],
    min_factors: int = 1,
) -> int:
    """Drop the single worst inactive factor if any qualify.

    A factor is "inactive" iff its R² is below ``threshold`` in every
    ``(group, view)`` cell. Among qualifying factors, the one with the
    smallest maximum-over-cells R² is removed. The model is never
    pruned below ``min_factors``.

    No-pruning mode
    ---------------
    If ``threshold is None`` the function is a no-op and returns ``-1``
    immediately, before any variance-explained computation. This is the
    library-default behaviour (``TrainingOptions.prune_threshold = None``)
    and mirrors mofapy2's ``dropR2=None``: no factor is ever dropped on
    a variance-explained criterion unless the caller sets a threshold.
    Both call sites in :func:`cling.inference.vi_loop.run_mfvi` (the
    scheduled prune and the forced final-prune at convergence) branch on
    this return value, so a ``None`` threshold cleanly disables pruning
    throughout the VI loop without any further guard.

    Tie-breaking
    ------------
    When two candidate factors have ``max-over-cells R²`` values within
    ``R2_EPS`` of each other, the lower-indexed one is dropped. This
    breaks ties stably across runs and platforms.

    Without this, BLAS reduction scheduling can produce ULP-level
    differences in the variance-explained computation that flip the
    ``argmin`` decision between bit-identical model states. The
    symptom is "two consecutive ``cling.fit(...)`` calls in the same
    process disagree on which near-zero factor was pruned, and the
    surviving columns end up sign-flipped" — see the failing
    ``test_fit_is_deterministic_under_seed[cling_ard]`` regression
    on Apple Accelerate (macOS arm64). Tie-stable selection eliminates
    that fragility: the dropped factor is now a deterministic function
    of the model state alone, not of BLAS scheduling.

    The behaviour change is bounded to the ULP boundary: it only
    affects which of two essentially-equal candidates is dropped, and
    only in the case where multiple candidates qualify. Both choices
    are mathematically equivalent for the active R² mass; the new
    behaviour is just one of them, picked deterministically.

    Returns
    -------
    int
        The index of the factor that was dropped, or ``-1`` if no
        factor qualified, the model is already at ``min_factors``, or
        pruning is disabled (``threshold is None``).
    """
    # No-pruning mode (mofapy2 ``dropR2=None`` parity): never drop.
    if threshold is None:
        return -1
    if model.K <= int(min_factors):
        return -1
    R2_kgm = model.variance_explained_per_factor_view_group()
    inactive = find_inactive_factors(R2_kgm, threshold)
    if not inactive.any():
        return -1
    # Same "worst inactive factor" rule as before: smallest max over
    # the trailing axes. ``reshape(K, -1).max(axis=1)`` works for both
    # ``(K, M)`` (legacy) and ``(K, G, M)`` (group-aware) shapes; at
    # G = 1 it reduces to ``R2_km.max(axis=1)`` byte-identically.
    worst_per_factor = R2_kgm.reshape(model.K, -1).max(axis=1)
    candidates = np.where(inactive)[0]
    cand_scores = worst_per_factor[candidates]
    # Tie-stable selection. See docstring "Tie-breaking" section.
    min_score = float(cand_scores.min())
    tied = candidates[cand_scores <= min_score + R2_EPS]
    drop_idx = int(tied.min())
    keep = np.ones(model.K, dtype=bool)
    keep[drop_idx] = False
    model.prune(keep)
    return drop_idx


__all__ = [
    "find_inactive_factors",
    "prune_inactive_factors",
]
