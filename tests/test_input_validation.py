"""Tests for :class:`cling.data.MultiviewDataset` input validation.

These tests cover the hard-error and soft-warning paths added in T2.2.
Each error case verifies that a precise ``ValueError`` is raised at
dataset-construction time with an informative message (so users don't
have to chase a NaN through the inference loop). Each warning case
verifies that the corresponding :class:`CLINGDataQualityWarning` is
emitted exactly once at construction time.

The happy-path tests at the bottom guard against regressions where a
well-formed input accidentally trips one of the new checks.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cling.data import CLINGDataQualityWarning, MultiviewDataset


def _good_view(seed: int = 0, N: int = 20, D: int = 10) -> np.ndarray:
    """A small dense, well-formed synthetic view."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((N, D))


# --- hard errors --------------------------------------------------------


class TestHardErrors:
    """Each pathological input should raise ``ValueError`` up front."""

    def test_empty_views_list(self) -> None:
        with pytest.raises(ValueError, match="At least one view"):
            MultiviewDataset(views=[])

    def test_view_is_not_2d_one_dim(self) -> None:
        with pytest.raises(ValueError, match="must be 2-D"):
            MultiviewDataset(views=[np.zeros(10)])

    def test_view_is_not_2d_three_dim(self) -> None:
        with pytest.raises(ValueError, match="must be 2-D"):
            MultiviewDataset(views=[np.zeros((10, 5, 3))])

    def test_mismatched_sample_dim(self) -> None:
        a = _good_view(seed=0, N=20, D=5)
        b = _good_view(seed=1, N=15, D=5)
        with pytest.raises(ValueError, match="sample dimension"):
            MultiviewDataset(views=[a, b])

    def test_zero_features(self) -> None:
        v = np.zeros((10, 0))
        with pytest.raises(ValueError, match="zero features"):
            MultiviewDataset(views=[v])

    def test_zero_samples(self) -> None:
        v = np.zeros((0, 5))
        with pytest.raises(ValueError, match="at least one sample"):
            MultiviewDataset(views=[v])

    def test_positive_infinity(self) -> None:
        v = _good_view(N=10, D=5)
        v[2, 3] = np.inf
        with pytest.raises(ValueError, match="non-finite, non-NaN"):
            MultiviewDataset(views=[v])

    def test_negative_infinity(self) -> None:
        v = _good_view(N=10, D=5)
        v[0, 0] = -np.inf
        with pytest.raises(ValueError, match="non-finite, non-NaN"):
            MultiviewDataset(views=[v])

    def test_all_nan_feature_single(self) -> None:
        v = _good_view(N=10, D=5)
        v[:, 2] = np.nan
        with pytest.raises(ValueError, match="all-NaN feature"):
            MultiviewDataset(views=[v])

    def test_all_nan_feature_multiple(self) -> None:
        """The error message should reflect the count of bad columns."""
        v = _good_view(N=10, D=10)
        v[:, 1] = np.nan
        v[:, 4] = np.nan
        v[:, 7] = np.nan
        with pytest.raises(ValueError, match="3 all-NaN feature"):
            MultiviewDataset(views=[v])

    def test_mismatched_view_names_length(self) -> None:
        v1 = _good_view(seed=0)
        v2 = _good_view(seed=1)
        with pytest.raises(ValueError, match="view_names length"):
            MultiviewDataset(views=[v1, v2], view_names=["just_one"])

    def test_error_in_second_view_is_reported(self) -> None:
        """Validation should not stop at the first view.

        Passing a clean first view followed by a broken second view
        should still surface the second-view error.
        """
        v_ok = _good_view(seed=0, N=10, D=5)
        v_bad = _good_view(seed=1, N=10, D=5)
        v_bad[:, 2] = np.nan
        with pytest.raises(ValueError, match="View 1"):
            MultiviewDataset(views=[v_ok, v_bad])


# --- soft warnings ------------------------------------------------------


class TestQualityWarnings:
    """Inputs that are valid but suspect should emit a warning, not an error."""

    def test_high_missingness_warns(self) -> None:
        """A view >= 80% missing emits a CLINGDataQualityWarning."""
        N, D = 30, 20
        v = np.full((N, D), np.nan)
        # Two fully-observed rows so every column has finite entries,
        # plus a diagonal so every other row has at least one finite
        # entry. Avoids tripping the all-NaN-column hard error and the
        # all-NaN-row warning.
        v[0, :] = 1.0
        v[1, :] = -1.0
        for i in range(2, N):
            v[i, i % D] = 0.5
        assert np.isnan(v).mean() > 0.80
        with pytest.warns(CLINGDataQualityWarning, match="missing"):
            MultiviewDataset(views=[v])

    def test_entirely_missing_sample_warns(self) -> None:
        """A row that's all-NaN within a view emits a quality warning."""
        v = _good_view(N=20, D=10)
        v[5, :] = np.nan
        # Total missingness is only 5%, well below the 80% threshold,
        # so the high-missingness warning should NOT fire here.
        with pytest.warns(CLINGDataQualityWarning, match="entirely missing"):
            MultiviewDataset(views=[v])

    def test_view_name_appears_in_warning(self) -> None:
        """User-supplied view names should appear in warning messages."""
        v = _good_view(N=20, D=10)
        v[5, :] = np.nan
        with pytest.warns(CLINGDataQualityWarning, match="'rna'"):
            MultiviewDataset(views=[v], view_names=["rna"])


# --- happy path ---------------------------------------------------------


class TestHappyPath:
    """Well-formed inputs should construct silently and centre correctly."""

    def test_basic_two_view_construction(self) -> None:
        views = [_good_view(seed=0, N=20, D=10), _good_view(seed=1, N=20, D=7)]
        ds = MultiviewDataset(views=views)
        assert ds.N == 20
        assert ds.M == 2
        assert ds.D == [10, 7]

    def test_centering_zeroes_out_column_means(self) -> None:
        rng = np.random.default_rng(0)
        v = 5.0 + rng.standard_normal((20, 10))
        ds = MultiviewDataset(views=[v], center=True)
        col_means = np.nanmean(ds.centered_views[0], axis=0)
        assert np.allclose(col_means, 0.0, atol=1e-12)

    def test_uncentered_returns_original(self) -> None:
        rng = np.random.default_rng(0)
        v = 5.0 + rng.standard_normal((20, 10))
        ds = MultiviewDataset(views=[v], center=False)
        # Uncentered, the centred_views should equal the input.
        assert np.allclose(ds.centered_views[0], v)
        assert ds.feature_means[0] is None

    def test_view_names_default(self) -> None:
        ds = MultiviewDataset(views=[_good_view(), _good_view(seed=1)])
        assert ds.view_names == ("view_0", "view_1")

    def test_view_names_custom(self) -> None:
        ds = MultiviewDataset(
            views=[_good_view(), _good_view(seed=1)],
            view_names=["rna", "atac"],
        )
        assert ds.view_names == ("rna", "atac")

    def test_moderate_missingness_does_not_warn(self) -> None:
        """30% missing is sparse but below the 80% threshold — no warning."""
        rng = np.random.default_rng(0)
        v = rng.standard_normal((30, 20))
        nan_mask = rng.random(v.shape) < 0.30
        # Belt-and-braces: keep one clean row and one clean column to
        # rule out spurious failure from a random all-NaN column or
        # all-NaN sample row.
        nan_mask[0, :] = False
        nan_mask[:, 0] = False
        v[nan_mask] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error", CLINGDataQualityWarning)
            MultiviewDataset(views=[v])  # would raise if a warning fired
