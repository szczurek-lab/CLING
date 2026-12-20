"""Public API coverage for the controlled benchmark stopping rule."""

import numpy as np
import pytest

import cling
from cling.inference import diagnostics, stability
from cling.inference.vi_loop import resolved_options


def _data(n=40, widths=(24, 21), seed=12):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, 2))
    return [scores @ rng.normal(size=(2, d)) + 0.3 * rng.normal(size=(n, d)) for d in widths]


@pytest.mark.parametrize("engine", ["gram", "complete", "pattern", "original"])
def test_fixed_width_public_api_and_archive(tmp_path, engine):
    views = _data(n=90 if engine == "gram" else 40)
    if engine == "pattern":
        views[0][::3, :8] = np.nan
    if engine == "original":
        views[0][np.arange(20), np.arange(20)] = np.nan
    fit = cling.fit(views, K_init=4, seed=2, max_iter=510)
    s = fit.training
    opts = fit.training_options
    assert opts.convergence_mode == "stability" and opts.max_iter == 510
    assert s.stability.get("form", s.stability["mode"]) == engine
    assert s.history_iterations == (250, 500, 510)
    assert s.n_iterations == 510 and not s.converged and s.stop_reason == "cap"
    assert s.K_history == (4, 4, 4)
    assert s.final_elbo == s.elbo_history[-1] == fit.model.compute_elbo()
    assert s.stability["trace"][-1]["kept"] == np.flatnonzero(fit.active_factor_mask()).tolist()
    loaded = cling.FittedModel.load(fit.save(tmp_path / "model.npz"))
    assert loaded.training_options == opts
    assert loaded.training.history_iterations == s.history_iterations
    assert loaded.training.stop_reason == s.stop_reason
    assert loaded.training.elbo_history == s.elbo_history
    assert loaded.training.stability["trace"] == s.stability["trace"]
    np.testing.assert_array_equal(loaded.get_factors(), fit.get_factors())


def test_complete_fit_and_first_qualifying_stop():
    views = _data(65, (5, 6))
    fit = cling.fit(views, K_init=2, seed=10, training=cling.TrainingOptions(verbose=False))
    s = fit.training
    assert fit.training_options.max_iter == 48000
    assert s.converged and s.stop_reason in ("early_exit", "three_blocks")
    assert s.n_iterations >= 4000 and s.n_iterations % 2000 == 0
    assert s.n_iterations == s.history_iterations[-1] == s.stability["quick"]
    model = cling.build(views, K_init=2, seed=10, hp=fit.hp)
    exact = cling.run(model, cling.TrainingOptions(max_iter=s.n_iterations, verbose=False))
    assert exact.training.converged and exact.training.stop_reason == "qualified_at_cap"
    np.testing.assert_allclose(fit.get_factors(), exact.get_factors(), atol=1e-12)


def test_masked_changes_exclude_unobserved_entries():
    views = _data()
    views[0][0, 0] = np.nan
    model = cling.build(views, K_init=1, seed=8)
    z = np.zeros((model.N, 1))
    w = np.zeros((sum(model.D), 1))
    z[0] = w[0] = 1.0
    keep = np.array([True])
    a, b = (z, w, keep, keep), (2 * z, w, keep, keep)
    for qr in (False, True):
        delta = diagnostics.compare(model, a, b, use_qr=qr)
        assert delta["full_drift"] == delta["retained_drift"] == 0


@pytest.mark.parametrize("kwargs", [
    {"center": False}, {"scale_views": True}, {"ard_factors": True},
    {"variant": "cling_pooling"}, {"groups": [0] * 20 + [1] * 20},
    {"prune_threshold": 0.01},
])
def test_auto_fallback_and_explicit_rejection(kwargs):
    views = _data()
    fit = cling.fit(views, seed=3, K_init=3, max_iter=2, **kwargs)
    assert fit.training_options.convergence_mode == "slow"
    assert fit.training.history_iterations == (1, 2)
    assert fit.training.stability is None
    with pytest.raises(ValueError, match="Stability"):
        cling.fit(views, seed=3, K_init=3, max_iter=2, convergence_mode="stability", **kwargs)


def test_defaults_and_explicit_legacy_path():
    model = cling.build(_data(), K_init=3, seed=8)
    assert resolved_options(model, cling.TrainingOptions()).max_iter == 48000
    old = cling.TrainingOptions(convergence_mode="slow")
    assert resolved_options(model, old).max_iter == 4000
    legacy = cling.fit(_data(), seed=8, K_init=3, convergence_mode="slow", max_iter=17)
    assert legacy.training.history_iterations == tuple(range(1, 18))
    assert legacy.training.stop_reason == "cap"
    assert legacy.training.stability is None


def test_gram_memory_guard(monkeypatch):
    monkeypatch.setattr(stability, "_MAX_GRAM_BYTES", 1)
    fit = cling.fit(_data(80), seed=2, K_init=3, max_iter=5)
    assert fit.training.stability["mode"] == "complete" and "form" not in fit.training.stability


@pytest.mark.parametrize("cap", [1, 500])
def test_zero_centered_variance_rejected_before_updates(cap):
    with pytest.raises(ValueError, match="nonzero variance"):
        cling.fit([np.ones((22, 5))], seed=2, K_init=3, max_iter=cap)


@pytest.mark.parametrize("as_dataset", [False, True])
def test_auto_prior_preserves_legacy_fallback(as_dataset):
    views = _data(1001, (5, 6))
    opts = cling.TrainingOptions(max_iter=2, verbose=False)
    for scaled, mode, rate in [(False, "stability", 1.0), (True, "slow", 2.5)]:
        data = cling.MultiviewDataset.from_arrays(views, scale_views=scaled) if as_dataset else views
        fit = cling.fit(data, K_init=3, seed=2, training=opts, scale_views=scaled and not as_dataset)
        assert fit.training_options.convergence_mode == mode
        assert fit.hp.shrinkage.b1 == fit.hp.shrinkage.b2 == rate
    hp = cling.CLINGHyperparameters(shrinkage=cling.ShrinkageHyperparameters(b1=1.5, b2=1.5))
    explicit = cling.fit(views, K_init=3, seed=2, hp=hp, training=opts)
    assert explicit.hp == hp


@pytest.mark.parametrize("variant", ["cling_mgp", "cling_ard"])
def test_ablation_stability_is_explicit_and_preserves_its_prior(variant):
    # N is large enough that ordinary CLING would enter the Gram engine.
    # Its shrinkage update is not valid for either ablation.
    views = _data(90, (8, 7))
    opts = dict(variant=variant, seed=2, K_init=4)
    legacy = cling.fit(views, **opts, max_iter=2)
    assert legacy.training_options.convergence_mode == "slow"
    training = cling.TrainingOptions(convergence_mode="stability", max_iter=250, verbose=False)
    fit = cling.fit(views, **opts, training=training)
    assert fit.training_options == training
    assert fit.training.history_iterations == (250,)
    assert fit.training.stability["mode"] == "complete"
    assert "form" not in fit.training.stability
    assert fit.training.stop_reason == "cap" and not fit.training.converged
    reference = cling.build(views, **opts, hp=fit.hp)
    for _ in range(250):
        reference.update_step()
    np.testing.assert_allclose(fit.training.final_elbo, reference.compute_elbo(), rtol=1e-10)
    np.testing.assert_allclose(fit.variance_explained_per_factor_view(),
                               reference.variance_explained_per_factor_view(), atol=1e-9)
    with pytest.raises(ValueError, match="Stability"):
        cling.fit(views, **opts, max_iter=2, convergence_mode="stability", prune_threshold=0.01)
