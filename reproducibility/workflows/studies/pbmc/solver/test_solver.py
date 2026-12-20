"""Small synthetic checks independent of the PBMC inputs and published scores."""

from math import cos

import numpy as np
import pytest

import cling
from . import fit_pbmc
from cling.inference.diagnostics import _direct_drifts, _qr_drifts, compare
from cling.inference.gram import _cross
from cling.inference.monitor import Monitor


def _data():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(90, 2))
    # Reverse insertion order deliberately. The benchmark fixes ATAC first.
    return {
        name: z @ rng.normal(size=(2, d)) + 0.3 * rng.normal(size=(90, d))
        for name, d in (("rna", 7), ("atac", 9))
    }


@pytest.mark.parametrize("duplicate", [False, True])
def test_compact_sweeps_match_full_model(duplicate):
    x = _data()
    if duplicate:
        x["rna"][:, 0] = x["atac"][:, 1]
    full = cling.build(
        [x["atac"], x["rna"]],
        K_init=5,
        seed=2,
        hp=cling.CLINGHyperparameters(shrinkage=cling.ShrinkageHyperparameters(b1=1.0, b2=1.0)),
    )
    model, stats = fit_pbmc(x, seed=2, k=5, cap=500)
    assert model.K == 5
    assert model.hp == full.hp
    assert stats["reason"] == "cap" and stats["quick"] is None
    assert stats["n_iterations"] == 500
    assert len(stats["trace"]) == len(stats["log"]) == 2
    for noise in full.tau:
        noise.refresh_residual()
    assert stats["initial"] == pytest.approx(full.compute_elbo(), rel=1e-10)
    for (t, elbo, passed), step in zip(stats["log"], stats["trace"]):
        for _ in range(250):
            full.update_step()
        assert t == step["t"] and passed is None
        assert elbo == pytest.approx(full.compute_elbo(), rel=1e-9)
        r2 = full.variance_explained_per_factor_view().max(1)
        np.testing.assert_allclose(r2, step["r"], atol=1e-9)
        assert np.flatnonzero(r2 >= 0.01).tolist() == step["kept"]
    assert stats["final_elbo"] == model.compute_elbo()
    np.testing.assert_allclose(model.get_factors(), full.get_factors(), atol=1e-8)
    np.testing.assert_allclose(model.factors.vi_var, full.factors.vi_var, atol=1e-8)
    np.testing.assert_allclose(
        model.variance_explained_per_factor_view(),
        full.variance_explained_per_factor_view(),
        atol=1e-9,
    )
    for node, attr in (
        ("loadings", "vi_mu"),
        ("loadings", "vi_var"),
        ("loadings", "E_y_hat_squared"),
        ("alpha", "E_alpha"),
        ("phi", "E_phi"),
        ("tau", "E_tau"),
        ("delta", "E_gamma"),
        ("observations", "residual_mean"),
    ):
        for a, b in zip(getattr(model, node), getattr(full, node)):
            np.testing.assert_allclose(getattr(a, attr), getattr(b, attr), atol=1e-8)


def test_no_label_or_masked_views():
    x = _data()
    with pytest.raises(ValueError, match="requires the"):
        fit_pbmc(dict(x, labels=np.zeros(90)), seed=0, k=5, cap=250)
    x["atac"][10, 2] = np.nan
    with pytest.raises(ValueError, match="fully observed"):
        fit_pbmc(x, seed=0, k=5, cap=250)


def test_cross_product_with_zero_and_tiny_columns():
    h = np.diag([0.5, 2.0, 3.0])
    c = np.array([[0, 0, 1], [0, 2.0**-600, 0], [0, 0, -4.0]])
    np.testing.assert_array_equal(_cross(h, c), h @ c)
    np.testing.assert_array_equal(_cross(h, c * 0), c * 0)


def test_sign_and_permutation_invariance_and_changed_selection():
    x = _data()
    m = cling.build([x["atac"], x["rna"]], K_init=4, seed=4)
    z = m.get_factors()
    w = np.vstack(m.get_weights())
    a = np.array([True, True, False, False])
    before = (z, w, a, a)
    perm = [1, 0, 3, 2]
    sign = np.array([-1.0, 1.0, -1.0, 1.0])
    after = (z[:, perm] * sign, w[:, perm] * sign, a, a)
    delta = compare(m, before, after)
    assert delta["valid"] and delta["same_raw"]
    assert delta["Z_min"] == pytest.approx(1.0)
    assert delta["W_min"] == pytest.approx(1.0)
    assert delta["full_drift"] < 1e-12
    assert delta["retained_drift"] < 1e-12
    b = np.array([False, True, True, True])
    changed = (z * 0.9, w, b, b)
    assert not compare(m, before, changed)["same_raw"]
    scale = sum(np.linalg.norm(o.Y) ** 2 for o in m.observations)
    for new in (changed, (z * 0.9, w, a, a)):
        np.testing.assert_allclose(
            _direct_drifts(m, before, new), _qr_drifts(before, new, scale), atol=1e-12
        )


def _monitor(steps, angle=0.0, gain=0.0, altered=None):
    """Feed fixed increments per checkpoint with optional disruptions."""
    monitor = Monitor(100)
    for t in range(250, steps + 1, 250):
        obs = dict(
            elbo=-3000.0 + t / 250 * gain,
            valid=True,
            same_raw=True,
            z_min=cos(angle),
            w_min=cos(angle),
            full_drift=0.0,
            retained_drift=0.0,
        )
        obs.update((altered or {}).get(t, {}))
        monitor.add(t, **obs)
    return monitor


def test_block_and_early_exit():
    # The first block lacks one comparison. A quiet second one suffices.
    assert _monitor(2000).passed is False
    assert _monitor(4000).quick == 4000
    # Trends that slow by >= 2x can satisfy the stricter angular threshold.
    movement = {t: {"z_min": cos(0.0008)} for t in range(2250, 3001, 250)}
    assert _monitor(4000, 0.0002, altered=movement).quick == 4000
    # Otherwise three consecutive passes are required.
    normal = _monitor(8000, angle=0.001)
    assert normal.quick == normal.standard == 8000
    # A quiet angular trace alone is insufficient for early exit.
    assert _monitor(4000, gain=0.001).quick is None


@pytest.mark.parametrize(
    "change",
    [
        {"same_raw": False},
        {"valid": False},
        {"z_min": cos(0.02)},
        {"w_min": cos(0.02)},
        {"full_drift": 0.0011},
        {"retained_drift": 0.0011},
        {"elbo": -3000.0001},
        {"elbo": -2999.9},
    ],
)
def test_instability_resets_qualifying_streak(change):
    altered = {6000: change}
    assert _monitor(6000, angle=0.001, altered=altered).passed is False
    assert _monitor(8000, angle=0.001, altered=altered).quick is None


def test_drift_is_cumulative_within_each_half_block():
    changes = {t: {"full_drift": 0.0003} for t in range(2250, 3001, 250)}
    assert _monitor(4000, altered=changes).passed is False
    assert _monitor(4000, angle=0.004).passed is False
