"""Numerical equivalence of fixed-rank sweeps with the model's CAVI updates."""

from copy import deepcopy

import numpy as np
import pytest

import cling
from cling.data import CLINGDataQualityWarning
from cling.inference.accelerated import Fast


def _views(masked):
    rng = np.random.default_rng(42)
    data = [rng.normal(size=(28, d)) + 2.0 for d in (11, 8, 6)]
    if masked:
        # Partially overlapping masks within and across views. One view
        # remains complete and one feature has a unique missingness pattern.
        data[0][::3, 1::2] = np.nan
        data[0][2::3, 0] = np.nan
        data[1][::4, :4] = np.nan
        data[1][::3, 4:7] = np.nan
    return data


def _assert_same(actual, expected):
    """Include auxiliary moments used by the next sweep and prediction caches."""
    for name in ("factors", "eta", "loadings", "tau", "alpha", "phi", "delta", "observations"):
        nodes = getattr(actual, name, None)
        if nodes is None:
            continue
        others = getattr(expected, name)
        pairs = zip(nodes, others) if isinstance(nodes, list) else [(nodes, others)]
        for node, reference in pairs:
            for key, value in vars(node).items():
                if key.startswith(("vi_", "E_", "residual_")):
                    np.testing.assert_allclose(
                        value,
                        getattr(reference, key),
                        rtol=2e-11,
                        atol=2e-11,
                        err_msg=f"{name}.{key}",
                    )
    np.testing.assert_allclose(actual.compute_elbo(), expected.compute_elbo(), rtol=1e-12)


@pytest.mark.parametrize("variant", ["cling", "cling_ard", "cling_mgp"])
@pytest.mark.parametrize("ard", [True, False])
@pytest.mark.parametrize("masked", [True, False])
def test_sweep_equivalence(variant, ard, masked):
    model = cling.build(_views(masked), variant=variant, ard_factors=ard, K_init=5, seed=3)
    reference = deepcopy(model)
    engine = Fast(model)
    assert engine.mode == ("pattern" if masked else "complete")
    np.testing.assert_array_equal(engine.r2(), reference.variance_explained_per_factor_view())

    # Check after one sweep and after multiple sweeps with deferred refreshes.
    for count in (1, 7):
        for _ in range(count):
            engine.step()
            reference.update_step()
        np.testing.assert_allclose(engine.objective(), reference.compute_elbo(), rtol=1e-12)
        np.testing.assert_allclose(
            engine.r2(), reference.variance_explained_per_factor_view(), atol=1e-12
        )
    engine.finish()
    _assert_same(model, reference)
    model.update_step()
    reference.update_step()
    _assert_same(model, reference)


@pytest.mark.parametrize("case", ["grouped", "pooling", "rank", "column_masks", "row_masks"])
def test_fallback_calls_standard_update(case):
    data = _views(False)
    opts = dict(K_init=4, seed=17, init_mode="random")
    if case == "grouped":
        opts["groups"] = np.arange(28) % 2
    elif case == "pooling":
        opts["variant"] = "cling_pooling"
    elif case == "rank":
        opts["K_init"] = 20  # K² > N max(D)
    elif case == "column_masks":
        data[0] = np.eye(28)
        np.fill_diagonal(data[0], np.nan)
    else:
        # Five bits encode 28 different row masks in just five columns.
        masks = (np.arange(28)[:, None] >> np.arange(5)) & 1
        data[0][:, :5][masks.astype(bool)] = np.nan
    model = cling.build(data, **opts)
    reference = deepcopy(model)
    engine = Fast(model)
    assert engine.mode == "original"
    engine.step()
    reference.update_step()
    engine.finish()
    _assert_same(model, reference)
    np.testing.assert_array_equal(engine.r2(), reference.variance_explained_per_factor_view())


@pytest.mark.parametrize("center,scale", [(False, False), (True, True)])
def test_nonstandard_preprocessing_uses_model_r2(center, scale):
    model = cling.build(_views(False), K_init=3, seed=7, center=center, scale_views=scale)
    engine = Fast(model)
    engine.step()
    np.testing.assert_array_equal(engine.r2(), model.variance_explained_per_factor_view())


def test_missing_entire_view_for_some_samples():
    data = _views(False)
    data[1][::4, :] = np.nan
    with pytest.warns(CLINGDataQualityWarning, match="entirely missing"):
        model = cling.build(data, K_init=3, seed=7)
    reference = deepcopy(model)
    engine = Fast(model)
    assert engine.mode == "pattern"
    engine.step()
    engine.finish()
    reference.update_step()
    _assert_same(model, reference)


@pytest.mark.parametrize("masked", [False, True])
def test_cancellation_and_finish_without_objective(masked):
    data = _views(masked)
    data[2][:, 0] = 0.0
    model = cling.build(data, K_init=1, init_mode="random", seed=3)
    reference = deepcopy(model)
    engine = Fast(model)
    engine.step()
    assert engine.slow_columns >= 1
    engine.finish()
    engine.finish()
    reference.update_step()
    _assert_same(model, reference)


@pytest.mark.parametrize("masked", [False, True])
def test_rank_change_rejected(masked):
    model = cling.build(_views(masked), K_init=3, seed=2)
    engine = Fast(model)
    model.prune(np.array([True, False, True]))
    with pytest.raises(ValueError, match="fixed rank"):
        engine.step()


def test_nonfinite_objective_rejected(monkeypatch):
    model = cling.build(_views(False), K_init=2, seed=1)
    engine = Fast(model)
    monkeypatch.setattr(model, "compute_elbo", lambda: np.nan)
    with pytest.raises(FloatingPointError, match="ELBO"):
        engine.objective()
