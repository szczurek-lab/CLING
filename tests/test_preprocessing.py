"""Tests for T2.4: optional per-view scaling and centering default.

The contract these tests pin down
---------------------------------
* Centering is on by default in ``MultiviewDataset`` and in
  ``cling.fit``, matching the conventions of mofapy2 and
  mofa-clustering. CLING's variational updates assume zero-mean
  inputs, and silently dropping centering would change the inferred
  factors in surprising ways.
* Per-view scaling is **off** by default. Most multi-omics workflows
  arrive on roughly comparable scales within each modality; turning
  on scaling is opt-in for the case where one view is orders of
  magnitude louder than the others.
* When opted in, the centered view is divided by its overall root-
  mean-square; the recovered scale factor is preserved on the dataset
  (``view_scales``) and round-tripped through ``FittedModel.save`` /
  ``FittedModel.load`` so analyses can be replayed exactly.
"""

from __future__ import annotations

import numpy as np

import cling
from cling.data import MultiviewDataset


def _two_views_with_disparate_scales(seed: int = 0):
    """Two views generated from a shared low-rank Z but at very different magnitudes.

    The second view's loadings and noise are 100x the first, the kind
    of imbalance ``scale_views=True`` is designed to neutralise.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((40, 3))
    W1 = rng.standard_normal((20, 3))
    W2 = 100.0 * rng.standard_normal((15, 3))
    v1 = Z @ W1.T + 0.3 * rng.standard_normal((40, 20))
    v2 = Z @ W2.T + 30.0 * rng.standard_normal((40, 15))
    return [v1, v2]


# ---------------------------------------------------------------------------
class TestCenteringDefault:
    """Centering is the default behaviour, matching mofapy2 / mofa-clustering."""

    def test_default_center_is_true(self):
        rng = np.random.default_rng(0)
        ds = MultiviewDataset(views=[rng.standard_normal((10, 5))])
        assert ds.center is True

    def test_default_fit_centers(self):
        """Each column of every processed view has zero mean by default."""
        rng = np.random.default_rng(0)
        v = 5.0 + rng.standard_normal((20, 10))  # mean ~5 per column
        ds = MultiviewDataset(views=[v])
        col_means = np.nanmean(ds.centered_views[0], axis=0)
        assert np.allclose(col_means, 0.0, atol=1e-12)
        # feature_means records what was subtracted, in original units
        assert ds.feature_means[0] is not None
        assert np.allclose(ds.feature_means[0], np.nanmean(v, axis=0))

    def test_center_false_does_not_subtract(self):
        rng = np.random.default_rng(0)
        v = 5.0 + rng.standard_normal((20, 10))
        ds = MultiviewDataset(views=[v], center=False)
        # No subtraction: column means survive intact.
        assert np.allclose(
            np.nanmean(ds.centered_views[0], axis=0),
            np.nanmean(v, axis=0),
        )
        assert ds.feature_means[0] is None

    def test_fit_default_passes_center_true_through(self):
        """cling.fit's default reaches the underlying dataset."""
        views = _two_views_with_disparate_scales()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            training=cling.TrainingOptions(max_iter=5, verbose=False),
        )
        assert fitted.center is True


# ---------------------------------------------------------------------------
class TestScaleViewsDefault:
    """Scaling is off by default (mofapy2 convention)."""

    def test_default_scale_views_is_false(self):
        rng = np.random.default_rng(0)
        ds = MultiviewDataset(views=[rng.standard_normal((10, 5))])
        assert ds.scale_views is False

    def test_default_no_scaling_applied(self):
        """Without opting in, view_scales is all None and magnitudes are untouched."""
        rng = np.random.default_rng(0)
        v = 5.0 * rng.standard_normal((20, 10))  # roughly unit-mean noise scaled by 5
        ds = MultiviewDataset(views=[v])
        assert ds.view_scales[0] is None
        # The processed view should match the centered view exactly
        # (no scaling applied), so its RMS should equal the RMS of the
        # original centered data.
        observed_rms = float(np.sqrt(np.nanmean(ds.centered_views[0] ** 2)))
        expected_rms = float(
            np.sqrt(np.nanmean((v - np.nanmean(v, axis=0)) ** 2))
        )
        assert np.isclose(observed_rms, expected_rms)


# ---------------------------------------------------------------------------
class TestScaleViewsOptIn:
    """When ``scale_views=True``, each view has unit RMS afterwards."""

    def test_scale_views_normalises_to_unit_rms(self):
        views = _two_views_with_disparate_scales()
        ds = MultiviewDataset(views=views, scale_views=True)
        for v_proc in ds.centered_views:
            rms = float(np.sqrt(np.nanmean(v_proc ** 2)))
            assert np.isclose(rms, 1.0, atol=1e-10)

    def test_scale_views_records_factor_per_view(self):
        """The recovered scale should reflect the original disparity.

        View 1 in the fixture has loadings/noise 100x larger than view 0,
        so its recorded scale factor should be substantially larger.
        """
        views = _two_views_with_disparate_scales()
        ds = MultiviewDataset(views=views, scale_views=True)
        assert all(s is not None for s in ds.view_scales)
        ratio = ds.view_scales[1] / ds.view_scales[0]
        # Loose bound: actual ratio is ~100, but the noise term shifts it.
        # Use 10 as a generous floor that any sensible implementation passes.
        assert ratio > 10.0

    def test_scale_views_works_with_center_false(self):
        """Scaling without centering still produces unit-RMS output."""
        rng = np.random.default_rng(0)
        # Pre-centred data so centering wouldn't do much anyway, but we
        # exercise the ``center=False`` + ``scale_views=True`` code path.
        v = rng.standard_normal((20, 10))
        ds = MultiviewDataset(views=[v], center=False, scale_views=True)
        rms = float(np.sqrt(np.nanmean(ds.centered_views[0] ** 2)))
        assert np.isclose(rms, 1.0, atol=1e-10)
        assert ds.feature_means[0] is None
        assert ds.view_scales[0] is not None


# ---------------------------------------------------------------------------
class TestScalingHandlesEdgeCases:
    def test_zero_variance_view_skips_scaling(self):
        """A view whose post-centering RMS is zero is left untouched.

        If every feature column is constant within a view, centering
        produces an all-zero array. RMS is then zero, and dividing
        would produce NaN/inf. The implementation must detect this and
        record ``view_scales[m] = None`` rather than poisoning the data.
        """
        # Each column is constant across samples (different value per column).
        v = np.tile(np.arange(5, dtype=float), (10, 1))
        ds = MultiviewDataset(views=[v], scale_views=True)
        assert np.all(np.isfinite(ds.centered_views[0]))
        assert np.allclose(ds.centered_views[0], 0.0)
        assert ds.view_scales[0] is None


# ---------------------------------------------------------------------------
class TestFitWithScaling:
    """End-to-end coverage: cling.fit honours scale_views and records it."""

    def test_fit_with_scale_views_runs(self):
        views = _two_views_with_disparate_scales()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            scale_views=True,
            training=cling.TrainingOptions(max_iter=15, verbose=False),
        )
        assert fitted.K >= 1
        assert fitted.scale_views is True
        assert fitted.center is True  # still default

    def test_fit_records_scale_views_in_metadata(self, tmp_path):
        views = _two_views_with_disparate_scales()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            scale_views=True,
            training=cling.TrainingOptions(max_iter=15, verbose=False),
        )
        path = fitted.save(tmp_path / "scaled.npz")
        loaded = cling.FittedModel.load(path)
        assert loaded.scale_views is True
        assert loaded.center is True

    def test_fit_default_records_no_scaling(self, tmp_path):
        """Without opting in, the saved archive shows ``scale_views=False``."""
        views = _two_views_with_disparate_scales()
        fitted = cling.fit(
            views,
            K_init=6,
            seed=0,
            training=cling.TrainingOptions(max_iter=5, verbose=False),
        )
        path = fitted.save(tmp_path / "unscaled.npz")
        loaded = cling.FittedModel.load(path)
        assert loaded.scale_views is False
        assert loaded.center is True
