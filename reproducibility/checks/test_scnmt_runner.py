"""Portable checks for the matched scNMT-seq runner, using synthetic data only."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml


@pytest.fixture
def runner(monkeypatch):
    workflow = Path(__file__).resolve().parents[1] / "workflows"
    monkeypatch.syspath_prepend(str(workflow))
    monkeypatch.syspath_prepend(str(workflow / "benchmarks"))
    from studies.scnmt.controlled import block, collect, fit, paths

    return SimpleNamespace(block=block, collect=collect, fit=fit, paths=paths)


def test_sc_order_and_physical_allocation(runner, monkeypatch, tmp_path):
    p = runner.paths
    orders = [p.order(i) for i in p.SEEDS]
    assert len(orders) == 25
    assert orders[0] == [
        "mofa",
        "cling",
        "mojitoo-official",
        "muvi",
        "multigrate-10",
        "multigrate-16",
        "pca",
    ]
    assert all(sorted(row) == sorted(p.METHODS) for row in orders)
    for position in zip(*orders):
        assert all(position.count(method) in (3, 4) for method in p.METHODS)
    topology = {i: (i // 8, i % 4) for i in range(16)}
    assert runner.block.choose(topology) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="four physical"):
        runner.block.choose({i: topology[i] for i in (0, 1, 4, 5, 8, 9, 10)})
    monkeypatch.setenv("CLING_CONDA_ENVS", str(tmp_path))
    for name in p.METHODS:
        env = p.environment(name)
        assert (
            env["MKL_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "4"
        )
        assert not env["CUDA_VISIBLE_DEVICES"] and "PYTHONPATH" not in env


def test_sc_native_selection_and_missingness(runner):
    x = np.array([[1.0, np.nan], [3.0, 5.0], [np.nan, 1.0]])
    np.testing.assert_array_equal(runner.fit.impute(x), [[1.0, 3.0], [3.0, 5.0], [2.0, 1.0]])
    assert np.isnan(x).sum() == 2
    r2 = np.zeros((30, 3))
    r2[4, 0] = 0.009
    np.testing.assert_array_equal(runner.fit.select(r2), [4])
    r2[7, 1], r2[12, 2] = 0.010, 0.012
    np.testing.assert_array_equal(runner.fit.select(r2), [7, 12])
    with pytest.raises(ValueError, match="variance matrix"):
        runner.fit.select(np.ones((10, 3)))


def test_sc_config_and_fit_selection(runner, monkeypatch):
    import cling

    config = yaml.safe_load(runner.paths.CONFIG.read_text())
    methods = config["methods"]
    assert list(methods) + list(config["native_embeddings"]) == list(runner.paths.METHODS)
    assert methods["mofa"]["hparams"]["iter"] == 4000
    assert methods["mofa"]["hparams"]["convergence_mode"] == "slow"
    assert config["native_embeddings"]["mojitoo-official"]["upstream"] == runner.paths.UPSTREAM
    assert [
        v["width"] for m, v in config["native_embeddings"].items() if m.startswith("multigrate")
    ] == [16, 10]
    rng = np.random.default_rng(42)
    data = {name: rng.normal(size=(50, 40)) for name in runner.paths.VIEWS}
    data["motif_met"][::2] = np.nan
    full = rng.normal(size=(50, 30))
    weights = [rng.normal(size=(40, 30)) for _ in data]
    r2 = np.zeros((30, 3))
    r2[2, 0] = 0.011
    r2[6, 1] = 0.010

    def fake_fit(views, **opts):
        assert np.isnan(views[1][::2]).all()
        assert opts["training"].convergence_mode == "stability"
        assert opts["training"].max_iter == 48000
        assert opts["K_init"] == 30 and opts["init_mode"] == "pca"
        assert opts["hp"].shrinkage.b1 == opts["hp"].shrinkage.b2 == 1.0
        assert opts["hp"].precision.a_alpha == opts["hp"].precision.b_alpha == 0.1
        return SimpleNamespace(
            get_factors=lambda: full,
            get_weights=lambda: weights,
            variance_explained_per_factor_view=lambda: r2,
            training=SimpleNamespace(
                converged=True, stability={"mode": "pattern", "final_elbo": -4.0}
            ),
        )

    monkeypatch.setattr(cling, "fit", fake_fit)
    monkeypatch.setattr(runner.fit, "inputs", lambda *_: (data, np.arange(50)))
    monkeypatch.setattr(runner.fit, "measured", lambda _: nullcontext())
    info = {}
    _, z, extra = runner.fit.fit_cling(methods["cling"], 1, None, info)
    np.testing.assert_array_equal(z, full[:, [2, 6]])
    np.testing.assert_array_equal(extra["kept"], [2, 6])
    assert info["passed"] and extra["Z_full"].shape == (50, 30)
    assert all(extra["W_full_" + v].shape == (40, 30) for v in data)
    assert extra["final_elbo"] == -4.0


def test_sc_measurement_guards(runner, tmp_path):
    order = runner.paths.order(0)
    pos = order.index("cling")
    cores = [0, 1, 2, 3]
    rec = dict(
        seed=0,
        job="example",
        name="node",
        chosen=cores,
        order=order,
        physical={str(k): [0, k] for k in cores},
        pre={"median": 1},
        post={"median": 1},
        cpu="x",
    )
    f = tmp_path / "private/0/cling.npz"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"synthetic test")
    base = dict(
        seed=0,
        position=pos,
        method="cling",
        node=rec["name"],
        job=rec["job"],
        socket=0,
        N=1518,
        K=1,
        embedding=str(f.relative_to(tmp_path)),
        embedding_sha=runner.paths.sha(f),
        z_digest="z",
        fit_seconds=1.0,
        pools_end=[{"threads": 4}],
    )
    w = dict(
        base,
        cores=cores,
        ok=True,
        exit=0,
        signals="10",
        samples=90,
        multi=0,
        peak_mib=2.0,
        process_tree_peak_mib=3.0,
        process_seconds=2.0,
        sweeps=22000,
        reason="three_blocks",
    )
    info = dict(
        base,
        cpus=cores,
        start_unix=1.0,
        end_unix=2.0,
        software={},
        initial_K=30,
        ceiling=48000,
        passed=True,
        kept=[2],
        solver=dict(quick=22000, n_iterations=22000, reason="three_blocks", trace=[{"kept": [2]}]),
    )

    def verify(worker):
        return runner.collect.verify_worker(tmp_path, rec, pos, worker, info)

    row = verify(w)
    assert row["peak_mib"] == 2.0 and row["fit_seconds"] == 1.0 and row["cores"] == "0.1.2.3"
    for bad in (
        dict(cores=[0, 1, 2, 8]),
        dict(node="other"),
        dict(position=2),
        dict(signals="1"),
        dict(sweeps=252),
        dict(reason="cap"),
        dict(peak_mib=0),
        dict(samples=0),
    ):
        with pytest.raises(ValueError):
            verify({**w, **bad})
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Embedding"):
        verify(w)
