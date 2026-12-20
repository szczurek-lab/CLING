"""Portable Evo-Devo fitting, allocation and measurement checks on synthetic inputs."""

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture
def runner(monkeypatch):
    workflow = Path(__file__).resolve().parents[1] / "workflows"
    monkeypatch.syspath_prepend(str(workflow))
    monkeypatch.syspath_prepend(str(workflow / "benchmarks"))
    from studies.evo_devo.controlled import block, collect, fit, paths

    return SimpleNamespace(block=block, collect=collect, fit=fit, paths=paths)


def test_evo_timing_slots_and_panel(runner, monkeypatch, tmp_path):
    p = runner.paths
    config = yaml.safe_load(p.CONFIG.read_text())
    assert config["n_seeds"] == len(p.SEEDS) == 25
    assert list(config["methods"]) + list(config["native_embeddings"]) == list(p.METHODS)
    assert config["native_embeddings"]["mojitoo-official"]["upstream"] == p.UPSTREAM
    assert config["methods"]["mofa"]["hparams"]["iter"] == 4000
    assert config["methods"]["mofa"]["hparams"]["convergence_mode"] == "slow"
    assert config["posthoc_prune_threshold"] == 0.01
    orders = [p.order(i) for i in p.SEEDS]
    # Hash of the ordered configuration names in all 25 recorded blocks.
    assert hashlib.sha256(json.dumps(orders).encode()).hexdigest() == (
        "78b9bdf09bf39b231f726f06cfc74b7b504975d6bc76a5fe6b8fc2da4e06958c"
    )
    for slot in zip(*orders):
        assert all(slot.count(m) in (3, 4) for m in p.METHODS)
    assert len(p.METHODS) == 8 and len(p.REPORTED) == 7
    assert [m for m in p.REPORTED if m.startswith("multigrate-")] == [
        "multigrate-16", "multigrate-25"
    ]
    topology = {i: (i // 8, i % 4) for i in range(16)}
    assert runner.block.choose(topology) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="four physical"):
        runner.block.choose({i: topology[i] for i in (0, 1, 4, 5, 8, 9, 10)})
    monkeypatch.setenv("CLING_CONDA_ENVS", str(tmp_path))
    for method in p.METHODS:
        env = p.environment(method)
        assert env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "4"
        assert not env["CUDA_VISIBLE_DEVICES"] and "PYTHONPATH" not in env


def test_evo_complete_views_and_inclusive_retention(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.paths, "FEATURES", 4)
    monkeypatch.setenv("EVO_DATA", str(tmp_path))
    frame = pd.DataFrame(np.arange(83 * 4, dtype=float).reshape(83, 4))
    for view in runner.paths.VIEWS:
        frame.to_csv(tmp_path / f"view_{view}.tsv", sep="\t")
    (tmp_path / "covariates.tsv").write_text("sample\tage\tspecies\n")
    data, samples = runner.fit.inputs(tmp_path)
    assert len(samples) == 83 and list(data) == list(runner.paths.VIEWS)
    assert len(runner.paths.fingerprints()["view_brain.tsv"]) == 64
    frame.iloc[::-1].to_csv(tmp_path / "view_liver.tsv", sep="\t")
    with pytest.raises(ValueError, match="aligned"):
        runner.fit.inputs(tmp_path)
    frame.iloc[1, 3] = np.inf
    frame.to_csv(tmp_path / "view_liver.tsv", sep="\t")
    with pytest.raises(ValueError, match="complete input"):
        runner.fit.inputs(tmp_path)
    r2 = np.zeros((30, 5))
    r2[4, 0] = 0.009
    np.testing.assert_array_equal(runner.fit.select(r2), [4])
    r2[7, 1], r2[12, 4] = 0.010, 0.012
    np.testing.assert_array_equal(runner.fit.select(r2), [7, 12])


def test_evo_worker_uses_stability_and_dense_sweep(runner, monkeypatch):
    import cling

    config = yaml.safe_load(runner.paths.CONFIG.read_text())["methods"]["cling"]
    rng = np.random.default_rng(42)
    data = {view: rng.normal(size=(43, 40)) for view in runner.paths.VIEWS}
    original = cling.fit

    def short_fit(views, **opts):
        assert opts["training"].convergence_mode == "stability"
        assert opts["training"].max_iter == 48000
        assert opts["K_init"] == 30 and opts["init_mode"] == "pca"
        assert opts["center"] and not opts["scale_views"]
        assert opts["hp"].shrinkage.b1 == opts["hp"].shrinkage.b2 == 2.5
        assert opts["hp"].precision.a_alpha == opts["hp"].precision.b_alpha == 0.1
        # Exercise the actual dense update for one checkpoint. A cap cannot certify convergence.
        opts["training"] = cling.TrainingOptions(
            convergence_mode="stability", max_iter=250, verbose=False
        )
        return original(views, **opts)

    monkeypatch.setattr(cling, "fit", short_fit)
    monkeypatch.setattr(runner.fit, "measured", lambda _: nullcontext())
    monkeypatch.setattr(runner.fit, "inputs", lambda _: (data, np.arange(43)))
    info = {}
    _, z, extra = runner.fit.fit_cling(config, 14, None, info)
    assert not info["passed"] and info["solver"]["reason"] == "cap"
    assert info["solver"]["mode"] == "complete"
    assert extra["Z_full"].shape == (43, 30)
    assert all(extra["W_full_" + v].shape == (40, 30) for v in data)
    np.testing.assert_array_equal(z, extra["Z_full"][:, extra["kept"]])
    np.testing.assert_array_equal(extra["kept"], runner.fit.select(extra["r2"]))
    assert extra["final_elbo"] == info["solver"]["final_elbo"]


def test_evo_collect_rejects_mismatched_measurements(runner, tmp_path):
    order = runner.paths.order(0)
    pos = order.index("multigrate-25")
    cores = [0, 1, 2, 3]
    rec = dict(
        seed=0, job="example", name="node", chosen=cores, order=order,
        physical={str(k): [0, k] for k in cores}, pre={"median": 1},
        post={"median": 1}, cpu="x",
    )
    f = tmp_path / "private/0/multigrate-25.npz"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"synthetic test")
    base = dict(
        seed=0, position=pos, method=order[pos], node=rec["name"], job=rec["job"],
        socket=0, N=83, K=25, embedding=str(f.relative_to(tmp_path)),
        embedding_sha=runner.paths.sha(f), z_digest="z", fit_seconds=1.0,
        pools_end=[{"threads": 4}],
    )
    worker = dict(
        base, cores=cores, ok=True, exit=0, signals="10", samples=90, multi=0,
        peak_mib=2.0, process_tree_peak_mib=3.0, process_seconds=2.0,
    )
    info = dict(
        base, cpus=cores, start_unix=1.0, end_unix=2.0, software={}, setting="evo",
        views=list(runner.paths.VIEWS),
    )

    def verify(w):
        return runner.collect.verify_worker(tmp_path, rec, pos, w, info)

    row = verify(worker)
    assert row["peak_mib"] == 2.0 and row["fit_seconds"] == 1.0 and row["cores"] == "0.1.2.3"
    for bad in (
        dict(cores=[0, 1, 2, 8]), dict(node="other"), dict(K=26), dict(signals="1"),
        dict(peak_mib=0), dict(samples=0), dict(process_seconds=0.5),
    ):
        with pytest.raises(ValueError):
            verify({**worker, **bad})
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Embedding"):
        verify(worker)
