"""Small scNMT-seq scoring regressions. Real embeddings and scib-metrics are external."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
sys.path.insert(0, str(WORKFLOWS))
from studies.scnmt.scoring import evaluate as ev  # noqa: E402
from studies.scnmt.embedding_umap import umap_figure as fig  # noqa: E402


def test_recovery_and_predictions_use_their_own_cell_sets():
    rng = np.random.default_rng(42)
    labels = np.repeat(["A", "B", "C"], [10, 10, 3])
    z = rng.normal(size=(len(labels), 3))
    z[labels == "C", 2] += 5
    design = pd.get_dummies(labels, dtype=float).to_numpy()
    residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
    expected = 1 - (residual ** 2).sum(0) / (20 * z.var(axis=0, ddof=1))
    np.testing.assert_allclose(ev.adjusted(z, labels), expected)
    # Rare class C contributes to the association, but not the prediction folds.
    first = ev.forest(z, labels, 4)
    other = ev.forest(z[:, :2], labels, 4)
    assert len(first) == 5
    assert {(f["n"], f["classes"]) for f in first} == {(20, 2)}
    assert [f["test_rows_sha"] for f in first] == [f["test_rows_sha"] for f in other]


def test_cell_alignment_and_native_width(tmp_path):
    ids = np.array(["c", "a", "b"])
    z = np.arange(30, dtype=np.float32).reshape(3, 10)
    path = tmp_path / "multigrate-10.npz"
    np.savez(path, Z=z, samples=ids)
    row = dict(method="multigrate-10", path=path, K=10, embedding_sha=ev.sha(path),
               z_digest=ev.digest(z))
    data = SimpleNamespace(ids=np.sort(ids))
    fit = ev.fit_data(row, data)
    assert fit.reordered
    np.testing.assert_array_equal(fit.z, z[[1, 2, 0]])
    with pytest.raises(ValueError, match="Incomplete Multigrate"):
        ev.fit_data(dict(row, method="multigrate-16"), data)
    with pytest.raises(ValueError, match="digest"):
        ev.fit_data(dict(row, embedding_sha="wrong"), data)
    with pytest.raises(ValueError, match="Cell coverage"):
        ev.fit_data(row, SimpleNamespace(ids=np.array(["a", "b", "x"])))


def test_masked_variance_respects_observed_cells():
    data = SimpleNamespace(X={"rna": np.array([[-1.0], [1.0], [np.nan]])})
    z = np.array([[-1., 1.], [1., 1.], [1e6, 1.]])
    fit = SimpleNamespace(full=z, W={"rna": np.array([[1., 0.]])}, saved_views={},
                          keep=np.array([0]), r2=np.array([[1.], [0.]]))
    assert ev.variance("cling", fit, data)["full_r2"] == 1
    fit.keep = np.array([1])
    with pytest.raises(ValueError, match="Retention"):
        ev.variance("cling", fit, data)


def test_loading_reference_uses_elbo_and_joint_matching(monkeypatch):
    monkeypatch.setattr(ev, "LINEAR", ("cling", "mofa"))
    monkeypatch.setattr(ev, "SEEDS", range(3))
    w, scores, elbos = {}, {}, {}
    for method in ev.LINEAR:
        for i in ev.SEEDS:
            z = np.eye(2) if i == 0 else np.array([[0., -1.], [1., 0.]])
            w[method, i] = scores[method, i] = z
            elbos[method, i] = [-10., -4., -4.][i] if method == "cling" else None
    refs, matches = ev.stability(w, scores, elbos)
    assert len(refs) == 4 and len(matches) == 8
    assert {(r["method"], r["reference_seed"]) for r in refs} == {("cling", 1), ("mofa", 0)}
    assert all(r["loading_stability"] == 1. for r in refs)
    assert all(r["sign"] * r["signed_score_corr"] == 1 for r in matches)
    elbos["cling", 0] = None
    with pytest.raises(ValueError, match="Incomplete ELBO"):
        ev.stability(w, scores, elbos)


def test_scib_uses_unrestricted_full_cohort(monkeypatch, tmp_path):
    """Mock the external CLI, checking the same options and output schema."""
    monkeypatch.setenv("CLING_CONDA_ENVS", str(tmp_path))
    row = dict(method="cling", seed=3, path=tmp_path / "fit.npz")
    fit = SimpleNamespace(z=np.ones((1518, 10)), reordered=False)
    data = SimpleNamespace(proc=tmp_path)
    metrics = {k: 0.75 if k in ev.BIO else 0.25 for k in ev.BIO + ev.BATCH}

    def fake(cmd, env, check):
        assert check and env["JAX_PLATFORMS"] == "cpu"
        assert cmd[3] == str(WORKFLOWS / "analysis/single_cell.py")
        assert cmd[4:8] == ["scnmt", "cling", str(row["path"]), str(tmp_path / "covariates.tsv")]
        assert cmd[9:] == ["--seed", "3", "--label", "celltype_coarse", "--batch", "embryo",
                           "--preprocessed", str(tmp_path)]
        fields = ["dataset", "method", "fit_seed", "width", "cells", "batches", "metric",
                  "score", "scib_metrics"]
        with open(cmd[8], "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for name, value in metrics.items():
                writer.writerow(["scnmt", "cling", 3, 10, 1518, 24, name, value, "0.5.9"])

    monkeypatch.setattr(ev.subprocess, "run", fake)
    result = ev.composites(ev.official(row, fit, data))
    assert result == pytest.approx(dict(bio=0.75, batch=0.25, overall=0.55))
    del metrics["kbet_per_label"]
    with pytest.raises(ValueError, match="Incomplete scIB"):
        ev.official(row, fit, data)


def test_figure_has_seven_seed_zero_panels():
    ref = json.loads((fig.HERE / "reference.json").read_text())
    assert ref["seed"] == 0 and ref["umap"] == fig.UMAP_OPTIONS
    assert list(fig.NAMES) == list(ev.METHODS)
    assert [p["name"] for p in ref["panels"]] == list(fig.NAMES.values())
    assert [p["rank"] for p in ref["panels"]] == [10, 23, 30, 20, 24, 16, 10]
    assert all(p["cells"] == 1518 for p in ref["panels"])
    bad = [dict(p) for p in ref["panels"]]
    bad[0]["coords_sha256"] = "modified"
    with pytest.raises(ValueError, match="coords_sha256"):
        fig.compare(dict(ref, panels=bad), ref)


def test_figure_points_match_all_seven_reference_hashes():
    points = json.loads((fig.HERE / "plot_data.json").read_text())
    reference = json.loads((fig.HERE / "reference.json").read_text())
    fig.validate_points(points, reference)
    points["coordinates"]["cling"][0][0] += 1
    with pytest.raises(ValueError, match="coords_sha256"):
        fig.validate_points(points, reference)


def test_figure_palette_and_label_integrity():
    points = json.loads((fig.HERE / "plot_data.json").read_text())
    reference = json.loads((fig.HERE / "reference.json").read_text())
    points["type_index"][0] = (points["type_index"][0] + 1) % 5
    with pytest.raises(ValueError, match="group assignments"):
        fig.validate_points(points, reference)
