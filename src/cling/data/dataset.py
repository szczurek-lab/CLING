"""Light-weight container for multi-view input data."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


class CLINGDataQualityWarning(UserWarning):
    """Soft warnings about input-data quality.

    Raised by :class:`MultiviewDataset` for issues that are not strictly
    invalid (the model can still fit) but that are likely to produce
    unreliable results: very high missingness in a view, samples that
    contribute nothing to a particular view, features that are all-NaN
    within a single group when ``center_groups=True``, and similar.

    Users who deliberately accept these conditions can silence the
    warning with::

        import warnings
        from cling.data import CLINGDataQualityWarning
        warnings.simplefilter("ignore", CLINGDataQualityWarning)
    """


# Fraction of missing entries in a single view above which the dataset
# emits a quality warning. Chosen so that genuinely sparse-but-fittable
# views (e.g. ~50% missing single-cell measurements) stay silent, while
# views that are mostly missing trigger the user to double-check.
_HIGH_MISSINGNESS_THRESHOLD = 0.8


def _validate_views(views: List[np.ndarray]) -> None:
    """Hard-error checks on the raw view list.

    The checks are deliberately ordered cheapest-first and grouped so
    that the first failing one short-circuits with a precise message
    rather than letting the user discover a downstream NaN much later.

    Raises
    ------
    ValueError
        If the input list is empty; any view is not 2-D; sample counts
        disagree across views; any view has zero features or zero
        samples; any view contains non-NaN non-finite entries (``+inf``
        or ``-inf``); or any feature column is entirely NaN globally
        (which would make ``nanmean`` produce NaN and silently
        propagate through the centred data and the whole inference
        loop). Per-group all-NaN features are handled separately by
        :func:`_center_view_per_group` with a warn-and-fallback policy.
    """
    if not views:
        raise ValueError("At least one view is required.")

    N = views[0].shape[0]
    if N < 1:
        raise ValueError(
            f"Views must contain at least one sample, got N={N}."
        )

    for i, v in enumerate(views):
        if v.ndim != 2:
            raise ValueError(f"View {i} must be 2-D, got shape {v.shape}.")
        if v.shape[0] != N:
            raise ValueError(
                f"All views must share the sample dimension; view {i} "
                f"has {v.shape[0]} samples but view 0 has {N}."
            )
        if v.shape[1] < 1:
            raise ValueError(
                f"View {i} has zero features; each view must have D_m >= 1."
            )

        # Reject +inf / -inf. NaN is the supported "missing" sentinel
        # and is allowed; inf is never allowed because it propagates
        # through every arithmetic op, including the SVD initialiser
        # and the residual / ELBO computations.
        non_nan = ~np.isnan(v)
        finite_or_nan = np.isfinite(v) | ~non_nan
        if not np.all(finite_or_nan):
            n_bad = int(np.sum(~finite_or_nan))
            raise ValueError(
                f"View {i} contains {n_bad} non-finite, non-NaN values "
                f"(e.g. +inf or -inf). Replace these with NaN (for "
                f"missing entries) or with finite numbers before fitting."
            )

        # Every feature column needs at least one observed value
        # globally; otherwise nanmean -> NaN, centred view is NaN, and
        # the inference loop silently propagates NaN everywhere. Note
        # that per-group all-NaN is allowed (sparse multi-omics
        # datasets routinely have entire-group gaps for some features)
        # and is handled by the centering step with a fallback.
        col_finite_count = np.sum(np.isfinite(v), axis=0)
        empty_cols = np.where(col_finite_count == 0)[0]
        if empty_cols.size > 0:
            preview = empty_cols[:5].tolist()
            more = (
                f" (and {empty_cols.size - 5} more)"
                if empty_cols.size > 5
                else ""
            )
            raise ValueError(
                f"View {i} has {empty_cols.size} all-NaN feature(s) at "
                f"indices {preview}{more}. Drop these features or fill "
                f"in some observations before fitting."
            )


def _emit_quality_warnings(
    views: List[np.ndarray], view_names: Sequence[str]
) -> None:
    """Soft warnings about input quality.

    Issues at this level do not break the fit but are likely to lead
    to disappointing results, so we surface them once at construction
    time rather than letting the user discover them by squinting at
    the converged ELBO.
    """
    for v, name in zip(views, view_names):
        total = int(v.size)
        if total == 0:
            continue
        n_missing = int(np.sum(np.isnan(v)))
        frac_missing = n_missing / total
        if frac_missing >= _HIGH_MISSINGNESS_THRESHOLD:
            warnings.warn(
                f"View {name!r} is {100 * frac_missing:.1f}% missing; "
                f"the fit may be unstable. Consider dropping this view "
                f"or imputing the dominant features.",
                CLINGDataQualityWarning,
                stacklevel=3,
            )

        # Samples that contribute nothing to *this* view. They are not
        # strictly invalid (the model still updates their Z from the
        # other views' likelihoods plus the prior), but they often
        # indicate a data-prep mistake.
        sample_finite_count = np.sum(np.isfinite(v), axis=1)
        empty_samples = np.where(sample_finite_count == 0)[0]
        if empty_samples.size > 0:
            preview = empty_samples[:5].tolist()
            more = (
                f" (and {empty_samples.size - 5} more)"
                if empty_samples.size > 5
                else ""
            )
            warnings.warn(
                f"View {name!r} has {empty_samples.size} sample(s) "
                f"entirely missing at row indices {preview}{more}; "
                f"these contribute nothing to the corresponding "
                f"view-specific likelihood.",
                CLINGDataQualityWarning,
                stacklevel=3,
            )


def _process_groups(
    groups: Optional[Sequence],
    N: int,
) -> Tuple[int, np.ndarray, Tuple[str, ...], np.ndarray, List[np.ndarray]]:
    """Resolve the user-supplied ``groups`` argument to internal arrays.

    Parameters
    ----------
    groups:
        ``None`` for the no-groups case; otherwise a 1-D sequence of
        length ``N`` carrying group labels (any hashable type — strings
        or ints typical). Coerced via ``np.unique(return_inverse=True)``
        to a canonical integer index.
    N:
        Number of samples (= ``views[0].shape[0]``).

    Returns
    -------
    G:
        Number of distinct groups; ``1`` if ``groups is None``.
    group_ix:
        ``(N,)`` int64 array mapping each sample to ``[0, G)``.
    group_names:
        Tuple of length ``G`` with the original labels (stringified) in
        the canonical order assigned by ``group_ix``.
    N_per_group:
        ``(G,)`` int64 array of per-group sample counts.
    group_member_indices:
        Length-``G`` list of int64 arrays; entry ``g`` holds the sample
        indices belonging to group ``g``. Useful for per-group scatter
        reductions in the centering and (later) τ updates.
    """
    if groups is None:
        return (
            1,
            np.zeros(N, dtype=np.int64),
            ("group_0",),
            np.array([N], dtype=np.int64),
            [np.arange(N, dtype=np.int64)],
        )

    groups_arr = np.asarray(groups)
    if groups_arr.ndim != 1 or groups_arr.shape[0] != N:
        raise ValueError(
            f"groups must be a 1-D sequence of length N={N}; "
            f"got shape {groups_arr.shape}."
        )

    unique_names, group_ix = np.unique(groups_arr, return_inverse=True)
    G = int(unique_names.shape[0])
    group_ix = group_ix.astype(np.int64)
    group_names = tuple(str(name) for name in unique_names)
    N_per_group = np.bincount(group_ix, minlength=G).astype(np.int64)
    group_member_indices = [
        np.where(group_ix == g)[0].astype(np.int64) for g in range(G)
    ]
    return G, group_ix, group_names, N_per_group, group_member_indices


def _center_view_per_group(
    v: np.ndarray,
    G: int,
    group_member_indices: List[np.ndarray],
    view_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """NaN-aware per-group per-feature centering for one view.

    For each ``(group, feature)`` cell computes ``np.nanmean`` over the
    samples in that group. If a cell is all-NaN (i.e. the feature is
    entirely missing within that group), the missing mean is filled by
    the across-group mean of the per-group means — i.e. the mean over
    the groups where the feature *is* observed. A
    :class:`CLINGDataQualityWarning` is emitted whenever the fallback
    is used.

    The all-NaN sample-feature entries themselves stay NaN in the
    centered output — subtracting any finite mean from NaN is NaN — so
    the downstream mask drops them from the likelihood. The fallback
    value therefore only affects predicted reconstruction in those
    cells, not the fit.

    Global all-NaN features are not handled here; :func:`_validate_views`
    rejects them up front. A defensive ``ValueError`` is raised below
    if one slips through.

    Returns
    -------
    centered:
        ``(N, D_m)`` view of ``v - feature_means[g(n)]`` per sample.
    feature_means:
        ``(G, D_m)`` matrix of the per-group means actually subtracted,
        with the sparse-group fallback already applied.
    """
    Dm = v.shape[1]
    feature_means_gd = np.empty((G, Dm), dtype=float)
    for g in range(G):
        idx = group_member_indices[g]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            feature_means_gd[g] = np.nanmean(v[idx], axis=0)

    nan_mask = np.isnan(feature_means_gd)
    if np.any(nan_mask):
        n_problematic = int(np.any(nan_mask, axis=0).sum())
        warnings.warn(
            f"View {view_name!r}: {n_problematic} feature(s) are "
            f"all-NaN in at least one group; centering those "
            f"(group, feature) cells with the across-group mean as "
            f"fallback. The mask drops these entries from the "
            f"likelihood, so the fallback only affects predicted "
            f"reconstruction.",
            CLINGDataQualityWarning,
            stacklevel=3,
        )
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            global_mu = np.nanmean(feature_means_gd, axis=0)  # (D_m,)
        # Defensive: _validate_views should have rejected global all-NaN
        # features already, but check here in case the validation path
        # is ever bypassed.
        if np.any(np.isnan(global_mu)):
            raise ValueError(
                f"View {view_name!r}: at least one feature is all-NaN "
                f"globally; this should have been caught by validation."
            )
        feature_means_gd = np.where(
            nan_mask, global_mu[None, :], feature_means_gd
        )

    centered = v.copy()
    for g in range(G):
        idx = group_member_indices[g]
        centered[idx] = v[idx] - feature_means_gd[g][None, :]
    return centered, feature_means_gd


@dataclass
class MultiviewDataset:
    """Multi-view observations on a shared set of ``N`` samples.

    Parameters
    ----------
    views:
        List of ``M`` arrays of shape ``(N, D_m)``. ``NaN`` entries are
        treated as missing.
    view_names:
        Optional human-readable names; defaults to ``["view_0", ...]``.
    center:
        Subtract a per-feature mean from each view. Default ``True``,
        matching mofapy2 / mofa-clustering. With ``center_groups=True``
        and ``G > 1`` the mean is computed per-group (MOFA+-aligned);
        otherwise it is global per feature (today's behaviour).
    scale_views:
        After centering, divide each view by its overall RMS so every
        view contributes equal total variance. Default ``False``
        (mofapy2 default). Always global, not per-group.
    groups:
        Optional 1-D sequence of length ``N`` of group labels (any
        hashable type — strings or ints typical). ``None`` (default)
        means "all samples in one group", which is the no-groups case
        and produces output bit-identical to the previous implementation.
        Labels are coerced to a canonical integer index via
        ``np.unique(return_inverse=True)``.
    center_groups:
        When ``True`` (default, MOFA+-aligned) and ``groups`` is
        provided with more than one group, centering subtracts the
        per-group per-feature mean instead of the global one. With
        ``G == 1`` (whether ``groups=None`` or a single-label
        argument) the flag has no effect — the single per-group mean
        is the global mean.

    Attributes set in ``__post_init__``
    -----------------------------------
    centered_views:
        Per-view arrays after centering (and, optionally, scaling).
        These are the values the model actually fits against.
    feature_means:
        Per-view, the column-wise mean that was subtracted, or ``None``
        if ``center=False``.

        Shape contract:

        * ``(D_m,)`` when ``G == 1`` or ``center_groups=False`` (global
          centering — today's behaviour).
        * ``(G, D_m)`` when ``G > 1`` and ``center_groups=True``
          (per-group centering — new behaviour for grouped data).

        This variable-shape contract preserves bit-identical output
        for the no-groups path (``groups=None``) and lets the model
        layer adopt the ``(G, D_m)`` form incrementally in a follow-up
        step. Consumers that need a uniform shape can use
        ``feature_means_per_group()``.
    view_scales:
        Per-view scalar divisor applied when ``scale_views=True``, or
        ``None`` otherwise.
    G:
        Number of distinct groups. ``1`` when ``groups=None``.
    group_ix:
        ``(N,)`` int64 array mapping each sample to ``[0, G)`` in the
        order assigned by ``group_names``.
    group_names:
        Tuple of length ``G`` with the original group labels
        (stringified) in canonical order.
    N_per_group:
        ``(G,)`` int64 array of per-group sample counts.
    group_member_indices:
        Length-``G`` list of int64 arrays; entry ``g`` holds the
        sample indices belonging to group ``g``.

    Raises
    ------
    ValueError
        On hard validation failures (see :func:`_validate_views`),
        ``view_names`` length mismatch, or ``groups`` not being a 1-D
        sequence of length ``N``.

    Warns
    -----
    CLINGDataQualityWarning
        On high per-view missingness, samples entirely missing within
        a view, and (with ``center_groups=True`` and ``G > 1``)
        features that are all-NaN within some group.

    Notes
    -----
    The new fields (``G``, ``group_ix``, ``group_names``,
    ``N_per_group``, ``group_member_indices``, ``center_groups``) are
    populated unconditionally for forward compatibility, but the model
    builders (``build_model``, ``build_model_mgp``, ``build_model_ard``,
    ``build_model_phidk``) do not yet consume them. Construct a
    grouped dataset for diagnostics; passing one to ``cling.build`` /
    ``cling.fit`` is supported but will currently behave as if
    ``groups`` were ``None`` from the model's perspective. Full
    group-aware inference is wired up in a follow-up PR (see
    ``docs/grouped_design.md``).
    """

    views: List[np.ndarray]
    view_names: Optional[Sequence[str]] = None
    center: bool = True
    scale_views: bool = False
    groups: Optional[Sequence] = None
    center_groups: bool = True

    # populated post-init
    centered_views: List[np.ndarray] = field(default_factory=list)
    feature_means: List[Optional[np.ndarray]] = field(default_factory=list)
    view_scales: List[Optional[float]] = field(default_factory=list)
    G: int = field(default=1)
    group_ix: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    group_names: Tuple[str, ...] = field(default_factory=tuple)
    N_per_group: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    group_member_indices: List[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.views = [np.asarray(v, dtype=float) for v in self.views]
        _validate_views(self.views)

        if self.view_names is None:
            self.view_names = tuple(f"view_{m}" for m in range(self.M))
        else:
            if len(self.view_names) != self.M:
                raise ValueError(
                    "view_names length must equal the number of views."
                )
            self.view_names = tuple(self.view_names)

        _emit_quality_warnings(self.views, self.view_names)

        # Resolve groups. The no-groups case returns G=1 and a single
        # all-zero group_ix, so the per-group branch below is never
        # taken and the rest of the pipeline matches the previous
        # implementation byte-for-byte.
        (
            self.G,
            self.group_ix,
            self.group_names,
            self.N_per_group,
            self.group_member_indices,
        ) = _process_groups(self.groups, self.N)

        self.centered_views = []
        self.feature_means = []
        self.view_scales = []
        for m, v in enumerate(self.views):
            if self.center:
                if self.G > 1 and self.center_groups:
                    # Per-group per-feature centering, with sparse-
                    # group fallback handled inside the helper.
                    v_proc, mu = _center_view_per_group(
                        v,
                        self.G,
                        self.group_member_indices,
                        str(self.view_names[m]),
                    )
                    self.feature_means.append(mu)  # (G, D_m)
                else:
                    # Global per-feature centering — preserved
                    # byte-for-byte from the previous implementation.
                    mu = np.nanmean(v, axis=0)
                    v_proc = v - mu
                    self.feature_means.append(mu)  # (D_m,)
            else:
                v_proc = v.copy()
                self.feature_means.append(None)

            # Per-view scaling stays global. Per-group scaling is not
            # part of this design — it would interact awkwardly with
            # per-group centering and is rarely needed for the kind of
            # comparable-magnitude multi-omics data CLING targets.
            if self.scale_views:
                sq_mean = float(np.nanmean(v_proc ** 2))
                if sq_mean > 0.0 and np.isfinite(sq_mean):
                    view_std = float(np.sqrt(sq_mean))
                    v_proc = v_proc / view_std
                    self.view_scales.append(view_std)
                else:
                    self.view_scales.append(None)
            else:
                self.view_scales.append(None)

            self.centered_views.append(v_proc)

    # --- accessors ----------------------------------------------------
    @property
    def N(self) -> int:
        return self.views[0].shape[0]

    @property
    def M(self) -> int:
        return len(self.views)

    @property
    def D(self) -> List[int]:
        return [v.shape[1] for v in self.views]

    def feature_means_per_group(self, m: int) -> Optional[np.ndarray]:
        """Return ``feature_means[m]`` normalised to shape ``(G, D_m)``.

        Convenience accessor for consumers that want a uniform shape
        regardless of whether per-group centering was active. Returns
        ``None`` if ``center=False`` (no centering performed).

        With the variable-shape contract of :attr:`feature_means`
        (``(D_m,)`` in the global-centering case, ``(G, D_m)`` in the
        per-group case), broadcasting the global mean across groups
        produces a uniform ``(G, D_m)`` matrix where every row equals
        the global mean. This is the right value for downstream code
        that wants ``feature_means[g(n)]`` per sample — for the
        no-groups case all samples are in group 0 and see the same row.
        """
        mu = self.feature_means[m]
        if mu is None:
            return None
        if mu.ndim == 1:
            # Global (D_m,) → broadcast to (G, D_m).
            return np.broadcast_to(mu[None, :], (self.G, mu.shape[0])).copy()
        return mu

    # --- builders -----------------------------------------------------
    @classmethod
    def from_arrays(
        cls,
        views: Sequence[np.ndarray],
        view_names: Optional[Sequence[str]] = None,
        center: bool = True,
        scale_views: bool = False,
        groups: Optional[Sequence] = None,
        center_groups: bool = True,
    ) -> MultiviewDataset:
        return cls(
            list(views),
            view_names=view_names,
            center=center,
            scale_views=scale_views,
            groups=groups,
            center_groups=center_groups,
        )


__all__ = ["MultiviewDataset", "CLINGDataQualityWarning"]
