"""Evo-Devo comparisons must be independent of the order of tied methods."""

import runpy
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
compare = runpy.run_path(str(ROOT / "paper.py"))["evo_comparisons"]


def test_species_tie_is_order_invariant():
    data = pd.read_csv(ROOT / "workflows/studies/shared/tables-1-and-2-seed-scores.csv",
                       float_precision="round_trip")
    scores = data.query("table == 1 and outcome == 'species'").pivot(
        index="seed", columns="method", values="score")
    results = compare(scores)
    assert results == compare(scores.iloc[:, ::-1])
    assert set(results) == {"cling", "mofa"}
    for leader, q in results.items():
        assert q["mojitoo"] == pytest.approx(1.1920928955078125e-7)
        assert {k for k, v in q.items() if v >= 0.05} | {leader} == {"cling", "mofa", "muvi", "pca"}
    assert results["cling"]["mofa"] == 1
    with pytest.raises(ValueError):
        compare(scores.iloc[:-1])
