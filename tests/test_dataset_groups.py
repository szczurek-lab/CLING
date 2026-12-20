"""Tests for the group-aware additions to :class:`MultiviewDataset`.

Covers PR step 1 of ``docs/grouped_design.md``:

* Backward compatibility: ``groups=None`` produces output bit-identical
  to the previous implementation (same ``feature_means`` shape, same
  centered values).
* Group resolution: int / string / numpy / pandas-like inputs all map
  to canonical ``(G, group_ix, group_names, N_per_group,
  group_member_indices)`` tuples.
* Per-group centering: subtracts the per-group per-feature mean and
  produces ``feature_means`` of shape ``(G, D_m)`` when ``G > 1`` and
  ``center_groups=True``.
* Sparse-group fallback: features that are all-NaN within some group
  trigger a :class:`CLINGDataQualityWarning` and use the across-group
  mean as the centering offset for those cells. The centered values at
  those positions remain NaN (the mask drops them downstream).
* Validation: global all-NaN features remain a hard error;
  wrong-length / wrong-ndim ``groups`` arguments are rejected.

The model layer does not yet consume the new fields (that is step 3 of
the design), so this file does not exercise ``cling.fit`` with grouped
data.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cling.data import CLINGDataQualityWarning, MultiviewDataset

# --- helpers ----------------------------------------------------------


def _make_views(seed: int = 0, N: int = 20, Ds=(10, 8)):
    """Deterministic Gaussian views with no missingness."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((N, D)) for D in Ds]


# --- backward compatibility ------------------------------------------


class TestBackwardCompatibility:
    """With ``groups=None`` everything must behave exactly as before."""

    def test_groups_none_yields_single_group(self):
        views = _make_views()
        ds = MultiviewDataset(views=views)
        assert ds.G == 1
        assert ds.group_ix.shape == (ds.N,)
        assert np.all(ds.group_ix == 0)
        assert ds.group_names == ("group_0",)
        assert ds.N_per_group.tolist() == [ds.N]
        assert len(ds.group_member_indices) == 1
        np.testing.assert_array_equal(
            ds.group_member_indices[0], np.arange(ds.N)
        )

    def test_groups_none_feature_means_shape_preserved(self):
        """``feature_means[m]`` is ``(D_m,)`` when ``groups=None``."""
        views = _make_views()
        ds = MultiviewDataset(views=views)
        for m, v in enumerate(views):
            assert ds.feature_means[m].shape == (v.shape[1],)

    def test_groups_none_centered_matches_global(self):
        """``centered_views[m]`` is bit-identical to ``v - nanmean(v)``."""
        views = _make_views()
        ds = MultiviewDataset(views=views)
        for m, v in enumerate(views):
            expected = v - np.nanmean(v, axis=0)
            np.testing.assert_array_equal(ds.centered_views[m], expected)

    def test_groups_none_with_nans(self):
        """NaN-aware centering unchanged when ``groups=None``."""
        rng = np.random.default_rng(0)
        v = rng.standard_normal((20, 8))
        mask = rng.random((20, 8)) < 0.1
        v[mask] = np.nan
        ds = MultiviewDataset(views=[v])
        np.testing.assert_array_equal(
            ds.feature_means[0], np.nanmean(v, axis=0)
        )

    def test_groups_none_no_warning(self):
        """Clean no-groups data raises no quality warning."""
        views = _make_views()
        with warnings.catch_warnings():
            warnings.simplefilter("error", CLINGDataQualityWarning)
            MultiviewDataset(views=views)  # must not warn


# --- group resolution ------------------------------------------------


class TestGroupResolution:
    """``np.unique(return_inverse=True)`` is the canonical mapping."""

    def test_int_groups(self):
        views = _make_views(N=10)
        groups = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
        ds = MultiviewDataset(views=views, groups=groups)
        assert ds.G == 3
        assert ds.N_per_group.tolist() == [4, 3, 3]
        assert ds.group_names == ("0", "1", "2")
        np.testing.assert_array_equal(
            ds.group_ix, np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
        )

    def test_string_groups_canonical_ordering(self):
        """String labels are sorted alphabetically by ``np.unique``."""
        views = _make_views(N=6)
        groups = ["b", "b", "a", "a", "c", "c"]
        ds = MultiviewDataset(views=views, groups=groups)
        assert ds.G == 3
        assert ds.group_names == ("a", "b", "c")
        np.testing.assert_array_equal(
            ds.group_ix, np.array([1, 1, 0, 0, 2, 2])
        )

    def test_numpy_groups(self):
        views = _make_views(N=4)
        groups = np.array([0, 1, 0, 1])
        ds = MultiviewDataset(views=views, groups=groups)
        assert ds.G == 2
        assert ds.N_per_group.tolist() == [2, 2]

    def test_group_member_indices_partition(self):
        """``group_member_indices`` must partition ``[0, N)``."""
        views = _make_views(N=12)
        groups = [0, 1, 2] * 4
        ds = MultiviewDataset(views=views, groups=groups)
        all_indices = np.concatenate(ds.group_member_indices)
        all_indices.sort()
        np.testing.assert_array_equal(all_indices, np.arange(12))

    def test_single_unique_group_collapses_to_g1(self):
        """User-supplied groups with one unique value → G=1 path."""
        views = _make_views(N=5)
        ds = MultiviewDataset(views=views, groups=["x"] * 5)
        assert ds.G == 1
        # G == 1 → global-centering branch; feature_means stays (D_m,).
        assert ds.feature_means[0].ndim == 1

    def test_wrong_length_groups_errors(self):
        views = _make_views(N=10)
        with pytest.raises(ValueError, match="length N=10"):
            MultiviewDataset(views=views, groups=[0, 1, 2])

    def test_2d_groups_errors(self):
        views = _make_views(N=4)
        with pytest.raises(ValueError, match="1-D"):
            MultiviewDataset(views=views, groups=np.zeros((4, 2)))


# --- per-group centering ---------------------------------------------


class TestPerGroupCentering:

    def test_per_group_means_subtracted(self):
        """After centering, per-group per-feature mean is ~0."""
        rng = np.random.default_rng(0)
        N, D = 12, 6
        v = rng.standard_normal((N, D))
        groups = np.array([0] * 6 + [1] * 6)
        # Inject a group-specific offset so per-group centering has
        # something to remove.
        v[groups == 0] += 5.0
        v[groups == 1] -= 3.0

        ds = MultiviewDataset(views=[v], groups=groups, center_groups=True)
        assert ds.feature_means[0].shape == (2, D)
        centered = ds.centered_views[0]
        np.testing.assert_allclose(
            centered[groups == 0].mean(axis=0), np.zeros(D), atol=1e-12
        )
        np.testing.assert_allclose(
            centered[groups == 1].mean(axis=0), np.zeros(D), atol=1e-12
        )

    def test_feature_means_record_offsets(self):
        """``feature_means[m][g]`` equals the per-group nanmean of v."""
        rng = np.random.default_rng(0)
        v = rng.standard_normal((10, 4)) + np.array([10, 0, -5, 0])[None, :]
        groups = np.array([0] * 5 + [1] * 5)
        ds = MultiviewDataset(views=[v], groups=groups, center_groups=True)
        for g in (0, 1):
            np.testing.assert_allclose(
                ds.feature_means[0][g], np.nanmean(v[groups == g], axis=0)
            )

    def test_center_groups_false_uses_global(self):
        """``center_groups=False`` with groups still does global centering."""
        rng = np.random.default_rng(0)
        v = rng.standard_normal((10, 5))
        groups = [0] * 5 + [1] * 5
        ds = MultiviewDataset(
            views=[v], groups=groups, center_groups=False
        )
        assert ds.feature_means[0].shape == (5,)
        np.testing.assert_array_equal(
            ds.feature_means[0], np.nanmean(v, axis=0)
        )

    def test_center_false_no_centering(self):
        """``center=False`` stores no feature means regardless of groups."""
        views = _make_views(N=20)
        groups = np.array([0] * 10 + [1] * 10)
        ds = MultiviewDataset(views=views, groups=groups, center=False)
        for mu in ds.feature_means:
            assert mu is None


# --- sparse-group fallback -------------------------------------------


class TestSparseGroupFallback:

    def _setup_sparse_view(self):
        rng = np.random.default_rng(0)
        v = rng.standard_normal((10, 3))
        groups = np.array([0] * 5 + [1] * 5)
        # Feature 1 is all-NaN in group 0 but observed in group 1.
        v[groups == 0, 1] = np.nan
        return v, groups

    def test_per_group_all_nan_emits_warning(self):
        v, groups = self._setup_sparse_view()
        with pytest.warns(
            CLINGDataQualityWarning, match="all-NaN in at least one group"
        ):
            MultiviewDataset(views=[v], groups=groups, center_groups=True)

    def test_per_group_all_nan_uses_across_group_mean(self):
        """Sparse cell gets the across-group mean as fallback."""
        v, groups = self._setup_sparse_view()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CLINGDataQualityWarning)
            ds = MultiviewDataset(
                views=[v], groups=groups, center_groups=True
            )
        # With only one group observing the feature, the across-group
        # mean equals that group's mean.
        expected = np.nanmean(v[groups == 1, 1])
        assert ds.feature_means[0][0, 1] == expected
        assert ds.feature_means[0][1, 1] == expected

    def test_per_group_all_nan_centered_values_stay_nan(self):
        """Centered values at all-NaN cells remain NaN; the mask drops them."""
        v, groups = self._setup_sparse_view()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CLINGDataQualityWarning)
            ds = MultiviewDataset(
                views=[v], groups=groups, center_groups=True
            )
        assert np.all(np.isnan(ds.centered_views[0][groups == 0, 1]))
        # Group 1's centered values for that feature should be finite.
        assert np.all(np.isfinite(ds.centered_views[0][groups == 1, 1]))

    def test_global_all_nan_still_errors(self):
        """Hard error preserved when a feature is all-NaN globally."""
        v = np.ones((10, 3))
        v[:, 1] = np.nan
        with pytest.raises(ValueError, match="all-NaN"):
            MultiviewDataset(views=[v])

    def test_no_nan_no_warning(self):
        rng = np.random.default_rng(0)
        v = rng.standard_normal((10, 3))
        groups = [0] * 5 + [1] * 5
        with warnings.catch_warnings():
            warnings.simplefilter("error", CLINGDataQualityWarning)
            ds = MultiviewDataset(
                views=[v], groups=groups, center_groups=True
            )
        assert ds.G == 2


# --- accessors --------------------------------------------------------


class TestAccessors:

    def test_feature_means_per_group_g1(self):
        """``feature_means_per_group`` broadcasts ``(D_m,)`` to ``(1, D_m)``."""
        views = _make_views()
        ds = MultiviewDataset(views=views)
        mu = ds.feature_means_per_group(0)
        assert mu.shape == (1, views[0].shape[1])
        np.testing.assert_array_equal(mu[0], ds.feature_means[0])

    def test_feature_means_per_group_g2(self):
        """With ``G=2`` per-group centering returns ``(G, D_m)`` directly."""
        views = _make_views(N=20)
        ds = MultiviewDataset(
            views=views, groups=[0] * 10 + [1] * 10, center_groups=True
        )
        mu = ds.feature_means_per_group(0)
        assert mu.shape == (2, views[0].shape[1])
        np.testing.assert_array_equal(mu, ds.feature_means[0])

    def test_feature_means_per_group_no_centering(self):
        """Returns ``None`` when no centering was performed."""
        views = _make_views()
        ds = MultiviewDataset(views=views, center=False)
        assert ds.feature_means_per_group(0) is None


# --- from_arrays builder ---------------------------------------------


class TestFromArrays:

    def test_from_arrays_accepts_groups(self):
        views = _make_views(N=10)
        ds = MultiviewDataset.from_arrays(
            views=views, groups=[0] * 5 + [1] * 5
        )
        assert ds.G == 2
        assert ds.feature_means[0].shape == (2, views[0].shape[1])

    def test_from_arrays_backward_compat(self):
        views = _make_views()
        ds = MultiviewDataset.from_arrays(views=views)
        assert ds.G == 1
        assert ds.feature_means[0].ndim == 1
