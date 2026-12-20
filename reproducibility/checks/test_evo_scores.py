"""Evo-Devo controlled scoring and table checks, using aggregate and synthetic inputs."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, StratifiedKFold

WF = Path(__file__).resolve().parents[1] / "workflows"
sys.path.insert(0, str(WF))
from studies.evo_devo.benchmark_scores import controlled, evaluate as ev  # noqa: E402
from studies.evo_devo.fit_diagnostics import summarize  # noqa: E402


def test_table_one_seed_and_cohort_coverage():
    scores = pd.read_csv(controlled.SHARED / controlled.MAIN, float_precision="round_trip")
    main = scores[scores.table == 1]
    methods = set(controlled.REPORTED) - {"mojitoo-official"} | {"mojitoo"}
    assert set(main.method) == methods
    assert len(main) == 350 and main.block.eq("prediction").all()
    for task in ("age", "species"):
        wide = main[main.outcome == task].pivot(index="seed", columns="method", values="score")
        assert list(wide.index) == list(range(25)) and np.isfinite(wide.to_numpy()).all()
        if task == "age":
            assert wide.mean().idxmax() == "cling"
            assert wide.cling.mean() == pytest.approx(0.9162341128238125)
        else:
            assert wide.cling.mean() == pytest.approx(wide.mofa.mean(), abs=1e-14)
            assert wide.cling.eq(wide.mofa).sum() == 23
    counts = pd.read_csv(controlled.HERE / "cohort-counts.csv").set_index("label")
    assert counts.n.to_dict() == controlled.SPECIES
    assert counts.min_age.eq(1).all() and counts.max_age.eq(counts.n).all()


def test_table_diagnostics_and_selected_seed():
    fits = summarize.seed_rows()
    summary = summarize.diagnostics()
    pd.testing.assert_frame_equal(
        summary, pd.read_csv(summarize.HERE / "fit-diagnostics-summary.csv"), atol=1e-13, rtol=1e-10
    )
    times = fits.pivot(index="seed", columns="method", values="wall_s")
    ratios = summarize.paired_ratios()
    for method, expected in (("mofa", "1.62"), ("muvi", "2.24")):
        assert times[method].gt(times.cling).all()
        assert ratios[method] == pytest.approx((times[method] / times.cling).median())
        assert f"{ratios[method]:.2f}" == expected
    cling = fits[fits.method == "cling"].set_index("seed")
    assert cling.sweeps.eq(14000).all() and cling.reason.eq("early_exit").all()
    assert cling.k.value_counts().to_dict() == {25: 24, 26: 1}
    within = pd.read_csv(controlled.HERE / "within-species.csv").set_index("method")
    assert set(within.index) == set(controlled.REPORTED)
    assert within.at["cling", "seed"] == cling.final_elbo.idxmax() == 14
    assert cling.at[14, "k"] == 26 and within.at["multigrate-25", "seed"] == 11


@pytest.mark.parametrize("column", ["seed", "position", "block", "wall_s", "r2_liver", "sweeps"])
def test_broken_diagnostics_rejected(tmp_path, column):
    fits = summarize.seed_rows()
    fits.loc[fits[fits.method == "cling"].index[0], column] = -1
    fits.to_csv(tmp_path / "fit-diagnostics-by-seed.csv", index=False)
    with pytest.raises(ValueError):
        summarize.paired_ratios(tmp_path)


def test_native_order_and_integrity(tmp_path):
    z = np.random.default_rng(42).normal(size=(83, 16)).astype("float32")
    ids = np.array([f"row-{i}" for i in range(len(z))])
    dest = tmp_path / "private" / "1" / "multigrate-16.npz"
    dest.parent.mkdir(parents=True)
    np.savez(dest, Z=z, samples=ids)
    row = dict(K=16, embedding=str(dest.relative_to(tmp_path)), embedding_sha=ev.sha(dest), z_digest=ev.digest(z))
    data = SimpleNamespace(ids=ids[::-1])
    fit = ev.fit_data(tmp_path, "multigrate-16", 1, row, data)
    np.testing.assert_array_equal(fit.z, z[::-1])
    with pytest.raises(ValueError, match="native coordinates"):
        ev.fit_data(tmp_path, "multigrate-16", 1, dict(row, z_digest="wrong"), data)


def test_reconstruction_uses_full_linear_fit_and_no_intercept_ols():
    z = np.array([[-1., 1.], [1., 1.], [-1., -1.], [1., -1.]])
    x = z @ np.array([[1.], [0.05]])
    fit = SimpleNamespace(full=z, W={"a": np.array([[1., 0.05]])}, by_view=np.ones(1),
                          keep=np.array([0]), r2=np.array([[1.], [0.0025]]) / 1.0025)
    result, r2 = ev.variance("cling", fit, {"a": x})
    assert result["full_r2"] == 1 and r2.shape == (1, 1)
    assert r2[0, 0] == pytest.approx(1.0 / 1.0025)
    fit.keep = np.array([1])
    with pytest.raises(ValueError, match="Factor selection"):
        ev.variance("cling", fit, {"a": x})
    # Shifting Z affects the fit because the OLS projection does not add a constant.
    shifted = z[:, :1] + 1
    result, _ = ev.variance("mojitoo-official", SimpleNamespace(z=shifted), {"a": z[:, :1]})
    assert result["full_r2"] == pytest.approx(0.5)


def test_orientation_and_folds():
    cov = pd.DataFrame([(s, t) for s, n in controlled.SPECIES.items() for t in range(1, n + 1)],
                       columns=["species", "age"])
    z = np.random.default_rng(1).normal(scale=0.1, size=(len(cov), 2))
    z[:, 0] -= cov.age.to_numpy()
    z[:, 1] += pd.factorize(cov.species)[0]
    signal, within, oriented, _ = ev.associations(z, cov)
    assert signal["stage_sign"] == -1 and signal["stage_factor"] == 1 and signal["species_factor"] == 2
    assert min(within.values()) > 0.99
    np.testing.assert_array_equal(oriented, -z[:, 0])
    for task, splitter in (("age", KFold), ("species", StratifiedKFold)):
        folds = ev.forest(z, cov[task], task, seed=3)
        expected = splitter(n_splits=5, shuffle=True, random_state=3).split(z, cov[task])
        assert [f["test_rows_sha"] for f in folds] == [ev.digest(i.astype("<i8")) for _, i in expected]
        assert all(f["n"] == 83 and np.isfinite(f["score"]) for f in folds)
