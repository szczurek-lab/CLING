"""Synthetic checks of GBM fitting, selection, scoring and cohort bookkeeping."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from lifelines.statistics import logrank_test


@pytest.fixture
def runner(monkeypatch, tmp_path):
    workflow = Path(__file__).resolve().parents[1] / "workflows"
    monkeypatch.syspath_prepend(str(workflow))
    monkeypatch.syspath_prepend(str(workflow / "benchmarks"))
    monkeypatch.setenv("GBM_RUN", str(tmp_path))
    monkeypatch.setenv("CLING_CONDA_ENVS", str(tmp_path))
    from studies.gbm.controlled import (
        block,
        clinical,
        collect,
        evaluate,
        fit,
        paths,
        projected,
    )

    return SimpleNamespace(
        block=block,
        collect=collect,
        fit=fit,
        paths=paths,
        evaluate=evaluate,
        projected=projected,
        clinical=clinical,
    )


def test_controlled_schedule_and_nine_configurations(runner):
    p = runner.paths
    assert len(p.SETTINGS) == 9
    for case, (k, shape, rate) in p.SETTINGS.items():
        spec = yaml.safe_load(p.config(case).read_text())
        assert spec["n_seeds"] == (25 if case == "gbm" else 10)
        assert spec["posthoc_prune_threshold"] == 0.01
        assert list(spec["methods"]) == (list(p.PANEL) if case == "gbm" else ["cling"])
        cfg = spec["methods"]["cling"]
        hp = cfg["hparams"]
        assert cfg["K_max"] == k and hp["max_iter"] == 48000
        assert hp["convergence_mode"] == "stability" and hp["prune_threshold"] is None
        assert hp["center"] and not hp["scale_views"] and hp["init_mode"] == "pca"
        assert hp["priors"]["shrinkage"] == dict(a1=shape, a2=shape, b1=rate, b2=rate)
        assert hp["priors"]["precision"] == dict(a_alpha=0.1, b_alpha=0.1)
    cfg = yaml.safe_load(p.CONFIG.read_text())["methods"]
    assert cfg["mofa"]["hparams"]["iter"] == 4000
    assert cfg["mofa"]["hparams"]["convergence_mode"] == "slow"
    assert cfg["sofa"]["hparams"]["guide"] == "gcimp"
    assert cfg["sofa"]["hparams"]["n_guided"] == 1
    assert all(c["K_max"] == 30 for c in cfg.values())
    orders = [p.order(seed) for seed in p.SEEDS]
    # Hash of the ordered method names in all 25 recorded blocks.
    assert hashlib.sha256(json.dumps(orders).encode()).hexdigest() == (
        "7f2acc53fc241e99c177f33e5c7b2e5760e7f9593ff8533481e18403c11bf1de"
    )
    for slot in zip(*orders):
        assert all(slot.count(method) == 5 for method in p.PANEL)
    for method, spec in cfg.items():
        assert p.python_for(method).parents[1].name == spec["env"]
        env = p.environment(method)
        assert (
            env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "4"
        )
        assert not env["CUDA_VISIBLE_DEVICES"] and "PYTHONPATH" not in env
    topology = {i: (i // 8, i % 4) for i in range(16)}
    assert runner.block.choose(topology) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="four physical"):
        runner.block.choose({i: topology[i] for i in (0, 1, 4, 5, 8, 9, 10)})


def test_gbm_keeps_strong_associations(runner):
    from real_gbm import scoring

    z = np.column_stack([np.tile([0., 1.], 8), np.repeat([0., 1.], 8)])
    ann = pd.DataFrame({"gcimp": z[:, 0], "methylation_status": z[:, 1], "idh1": z[:, 0]})
    metrics, assoc = scoring.score_fit(z, None, None, ann, seed=0)
    assert metrics["assoc_max"]["gcimp"] == pytest.approx(1.0)
    assert metrics["assoc_max"]["methylation_status"] == pytest.approx(1.0)
    pair = runner.evaluate.axes(assoc, z)
    assert pair["axis_factor"] == 1 and pair["second_factor"] == 2


def test_sofa_observes_only_partial_guide(runner, tmp_path):
    from common.methods.sofa import _binarize_guide

    samples = [f"example{i}" for i in range(278)]
    labels = pd.DataFrame(
        dict(gcimp=["G-CIMP"] * 25 + ["non-G-CIMP"] * 250 + [None] * 3, other=np.arange(278)),
        index=samples,
    )
    pd.DataFrame(dict(extra=np.arange(278)), index=samples).to_csv(
        tmp_path / "covariates.tsv", sep="\t"
    )
    labels.iloc[::-1].to_csv(tmp_path / "labels.tsv", sep="\t")
    guide = runner.fit.guide(tmp_path, samples)
    assert list(guide) == ["gcimp"]
    np.testing.assert_equal(
        _binarize_guide(guide.gcimp, "G-CIMP"), np.r_[np.ones(25), np.zeros(250), [np.nan] * 3]
    )
    labels.fillna("non-G-CIMP").to_csv(tmp_path / "labels.tsv", sep="\t")
    with pytest.raises(ValueError, match="guide mask"):
        runner.fit.guide(tmp_path, samples)


def test_paired_workers_use_complete_sweep_and_native_coordinates(runner, monkeypatch):
    import cling

    cfg = yaml.safe_load(runner.paths.CONFIG.read_text())["methods"]
    rng = np.random.default_rng(42)
    views = {view: rng.normal(size=(43, 40)) for view in runner.paths.VIEWS}
    original = cling.fit

    def short_fit(data, **options):
        assert options["training"].convergence_mode == "stability"
        assert options["training"].max_iter == 48000
        assert options["K_init"] == 30 and options["init_mode"] == "pca"
        assert options["center"] and not options["scale_views"]
        assert options["hp"].shrinkage.b1 == options["hp"].shrinkage.b2 == 2.5
        assert options["hp"].precision.a_alpha == options["hp"].precision.b_alpha == 0.1
        options["training"] = cling.TrainingOptions(
            convergence_mode="stability", max_iter=250, verbose=False
        )
        return original(data, **options)

    monkeypatch.setattr(cling, "fit", short_fit)
    monkeypatch.setattr(runner.fit, "measured", lambda _: nullcontext())
    monkeypatch.setattr(
        runner.fit, "inputs", lambda _: ({k: v.copy() for k, v in views.items()}, np.arange(43))
    )
    for method in ("cling", "pca"):
        info = dict(method=method)
        worker = runner.fit.fit_cling if method == "cling" else runner.fit.fit_linear
        _, z, extra = worker(cfg[method], 6, None, info)
        if method == "cling":
            assert not info["passed"] and info["solver"]["reason"] == "cap"
            assert info["solver"]["mode"] == "complete"
            assert extra["final_elbo"] == info["solver"]["final_elbo"]
        assert extra["Z_full"].shape == (43, 30)
        assert all(extra["W_full_" + v].shape == (40, 30) for v in views)
        np.testing.assert_array_equal(z, extra["Z_full"][:, extra["kept"]])
        np.testing.assert_array_equal(extra["kept"], runner.fit.select(extra["r2"]))
        for i, v in enumerate(views):
            y = views[v] - views[v].mean(0)
            full = extra["Z_full"] @ extra["W_full_" + v].T
            np.testing.assert_allclose(
                extra["var_expl_per_view_full"][i], 1 - ((y - full) ** 2).sum() / (y * y).sum()
            )


def test_singleton_event_ties_and_group_swap(runner):
    from benchmarks.real_gbm.gbm_logrank import logrank2

    t = np.array([1.0, 2.0, 2.0, 2.0, 3.0, 5.0, 8.0])
    e = np.array([1, 1, 0, 1, 1, 0, 1])
    g = np.array([0, 1, 1, 0, 0, 0, 1], bool)
    expected = logrank_test(t[g], t[~g], event_observed_A=e[g], event_observed_B=e[~g])
    for mask in (g, ~g):
        stat, p = logrank2(t, e, mask)
        assert stat == pytest.approx(expected.test_statistic, abs=1e-14)
        assert p == pytest.approx(expected.p_value, abs=1e-14)
        assert runner.clinical.logrank(t, e, mask) == pytest.approx(p)
        # Replacing the sole last event by censoring must leave the score unchanged.
        np.testing.assert_allclose(logrank2(t, np.r_[e[:-1], 0], mask), (stat, p), atol=1e-14)
    assert np.isnan(logrank2(t, e, np.ones_like(e))[1])
    with pytest.raises(ValueError, match="binary"):
        logrank2(t, e, np.full_like(e, 2))


def test_bh_family_with_all_ties(runner):
    fields = {
        f"{kind}_{label}": 0.5
        for kind in ("decode_balacc", "assocmax")
        for label in runner.evaluate.LABELS
    }
    frame = pd.DataFrame(
        [dict(seed=s, method=m, **fields) for s in range(25) for m in runner.paths.PANEL]
    )
    frame.loc[frame.method == "cling", "assocmax_gcimp"] = 0.9
    out = runner.evaluate.tests(frame)
    assert len(out) == 24 and "sofa" not in out.method.values
    gc = out.metric == "assocmax_gcimp"
    assert (out.loc[gc, "stars"] == "***").all() and (out.loc[gc, "positive"] == 25).all()
    assert (out.loc[~gc, "q_bh"] == 1).all() and (out.loc[~gc, "ties"] == 25).all()


def test_selection_and_projection_masks(runner):
    r2 = np.zeros((30, 2))
    r2[3, 0] = 0.009
    np.testing.assert_array_equal(runner.fit.select(r2), [3])
    r2[6, 1], r2[8, 0] = 0.01, 0.012
    np.testing.assert_array_equal(runner.fit.select(r2), [6, 8])
    keep = runner.projected.keep_indices
    np.testing.assert_array_equal(keep(r2.max(1), 0.0)[0], np.arange(30))
    np.testing.assert_array_equal(keep(r2.max(1), 0.01)[0], [6, 8])
    assert keep(r2.max(1), 0.05)[1]
    rng = np.random.default_rng(6)
    w = rng.normal(size=(20, 3))
    target = rng.normal(size=(6, 3))
    present = np.ones((len(target), len(w)), dtype=bool)
    present[::2, :4] = False
    present[1::2, -4:] = False
    x = target @ w.T
    x[~present] = 1.0e8
    np.testing.assert_allclose(runner.projected.project(x, present, w), target, atol=1e-12)
    loss = runner.projected.validation_loss((x, present), [np.array([4, 5]), np.array([13, 15])], w)
    np.testing.assert_allclose(loss, [0.0, 0.0], atol=1e-24)


def test_collect_validates_timing_and_placement(runner, tmp_path):
    p = runner.paths
    order = p.order(0)
    pos = order.index("sofa")
    slots = [0, 1, 2, 3]
    block = dict(
        seed=0,
        job="example",
        name="node",
        chosen=slots,
        order=order,
        physical={str(k): [0, k] for k in slots},
        pre={"median": 1},
        post={"median": 1},
        cpu="x",
    )
    f = tmp_path / "private/0/sofa.npz"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"synthetic test")
    base = dict(
        seed=0,
        position=pos,
        method=order[pos],
        node=block["name"],
        job=block["job"],
        socket=0,
        N=p.N,
        K=25,
        embedding=str(f.relative_to(tmp_path)),
        embedding_sha=p.sha(f),
        z_digest="z",
        fit_seconds=1.0,
        pools_end=[{"threads": 4}],
    )
    worker = dict(
        base,
        cores=slots,
        ok=True,
        exit=0,
        signals="10",
        samples=90,
        multi=0,
        peak_mib=2.0,
        process_tree_peak_mib=3.0,
        process_seconds=2.0,
    )
    info = dict(
        base,
        cpus=slots,
        start_unix=1.0,
        end_unix=2.0,
        software={},
        setting="gbm",
        views=list(p.VIEWS),
    )

    def verify(w):
        return runner.collect.verify_worker(tmp_path, block, pos, w, info)

    row = verify(worker)
    assert row["peak_mib"] == 2.0 and row["fit_seconds"] == 1.0 and row["cores"] == "0.1.2.3"
    for bad in (
        dict(cores=[0, 1, 2, 8]),
        dict(node="other"),
        dict(K=26),
        dict(signals="1"),
        dict(peak_mib=0),
        dict(samples=0),
        dict(process_seconds=0.5),
    ):
        with pytest.raises(ValueError):
            verify({**worker, **bad})
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Embedding"):
        verify(worker)


def test_age_and_survival_use_explicit_cohorts(runner):
    clinical = runner.clinical
    rng = np.random.default_rng(42)
    n = 278
    idx = np.arange(n)
    ann = pd.DataFrame(
        dict(
            AGE=rng.normal(size=n),
            OS_STATUS=np.where(idx < 223, "1", "0"),
            OS_MONTHS=np.arange(n, dtype=float),
            gcimp=np.where(idx % 5, "non-G-CIMP", "G-CIMP"),
        )
    )
    ann.loc[277, "AGE"] = np.nan
    ann.loc[[274, 275, 277], "gcimp"] = None
    ann.loc[[276, 277], "OS_MONTHS"] = np.nan
    t, e, ok, _ = clinical.survival_data(ann)
    assert len(t) == 276 and e.sum() == 223
    assert np.isfinite(clinical.indicator(ann)[ok]).sum() == 274
    signals = rng.normal(size=(n, 2))
    age = clinical.age_table(signals, ann)
    assert (age.n_age == 277).all() and (age.n_complete == 275).all()
    # Changing scores for patients without a guide can only affect the full age cohort.
    signals[[274, 275, 277], :] = 1.0e3
    modified = clinical.age_table(signals, ann)
    for field in ("partial_spearman", "spearman_complete"):
        np.testing.assert_array_equal(age[field], modified[field])
    assert not np.allclose(age.ranked_age_score_adj_R2, modified.ranked_age_score_adj_R2)
