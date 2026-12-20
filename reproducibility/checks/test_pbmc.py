"""Regression tests for the controlled PBMC tables and seed pairing."""

import runpy
import shutil
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1] / "workflows/studies/pbmc"
DATA = ROOT / "table_c9"
REPLAY = runpy.run_path(str(DATA / "summarize.py"))


def test_pbmc_matched_time_ratios():
    raw = pd.read_csv(DATA / "resources-by-seed.csv")
    times = raw.pivot(index="seed", columns="method", values="fit_seconds")
    assert times.index.tolist() == list(range(25))
    ratios = REPLAY["paired_ratios"](DATA)
    for method, expected in (("mofa", "7.37"), ("muvi", "3.87")):
        paired = times[method] / times["cling"]
        assert paired.gt(1).all()
        assert ratios[method] == pytest.approx(paired.median(), abs=1e-12, rel=0)
        assert f"{ratios[method]:.2f}" == expected


@pytest.mark.parametrize("column", ["seed", "position", "block"])
def test_pbmc_rejects_broken_pairing(tmp_path, column):
    rows = REPLAY["read"](DATA / "resources-by-seed.csv")
    # Keep every elapsed time unchanged, corrupt one field of a single run.
    rows[0][column] = "99"
    REPLAY["write"](tmp_path / "resources-by-seed.csv", rows)
    with pytest.raises(ValueError):
        REPLAY["paired_ratios"](tmp_path)


def test_pbmc_rejects_inconsistent_neighbours(tmp_path):
    for name in ("diagnostics.csv", "matched_scores.csv", "resources-by-seed.csv"):
        shutil.copyfile(DATA / name, tmp_path / name)
    rows = REPLAY["read"](DATA / "pairs.csv")
    rows[0]["nn15_hits"] = str(int(rows[0]["nn15_hits"]) - 1)
    REPLAY["write"](tmp_path / "pairs.csv", rows)
    with pytest.raises(ValueError, match="overlap mismatch"):
        REPLAY["build"](tmp_path)


def test_pbmc_reference_and_retention():
    fits = pd.read_csv(ROOT / "enrichment/results/fit_checks.csv").set_index("seed", verify_integrity=True)
    assert sorted(fits.index) == list(range(25))
    assert fits.final_elbo.idxmax() == 3
    assert fits.stop.value_counts().to_dict() == {14000: 1, 16000: 23, 18000: 1}
    counts = pd.read_csv(ROOT / "threshold_sensitivity/cuts.csv").query("cut == 0.01")
    widths = pd.read_csv(DATA / "resources-by-seed.csv").query("method == 'cling'")
    assert counts.set_index("seed").factors.sort_index().to_dict() == dict.fromkeys(range(25), 12)
    assert widths.set_index("seed").K.sort_index().to_dict() == dict.fromkeys(range(25), 12)
