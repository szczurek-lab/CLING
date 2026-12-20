"""Regression tests for controlled scNMT-seq aggregate replay."""

import json
import runpy
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "workflows" / "studies"
BENCH = STUDIES / "scnmt" / "benchmark_scores"
DIAG = STUDIES / "scnmt" / "fit_diagnostics"
REPLAY = runpy.run_path(str(BENCH / "controlled.py"))
SCORES, FITS = REPLAY["SCORES"], REPLAY["DIAG"]


def test_score_summary_and_pairing(tmp_path):
    SCORES["main"](tmp_path, STUDIES / "shared")
    for filename in ("scores-by-seed.csv", "endpoint-summary.csv", "table2-presentation.csv", "table2-paired-tests.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / filename), pd.read_csv(BENCH / filename),
                                      rtol=1e-10, atol=1e-13)
    tests = pd.read_csv(tmp_path / "table2-paired-tests.csv")
    assert tests.groupby("block").size().eq(18).all()
    overall = tests[tests.outcome == "overall"].set_index("other")
    assert overall.winner.eq("cling").all()
    assert overall.loc["mofa", "q"] == pytest.approx(0.6720751523971558)
    outside = overall[~overall.in_bold_set]
    assert outside.other_mean.idxmax() == "mojitoo"
    assert outside.loc["mojitoo", "q"] == pytest.approx(0.0001947641372680664)


def test_composites_use_all_ten_components():
    scores = SCORES["method_scores"](STUDIES / "shared")
    scores.loc[scores.outcome == "asw_label", "score"] += 0.001
    with pytest.raises(ValueError, match="Composite bio"):
        SCORES["validate"](scores)


def test_cohort_counts_and_ties():
    counts = BENCH / "cohort-counts.csv"
    labels = SCORES["cohort_counts"](pd.read_csv(counts))
    fine = labels[(labels.task == "celltype_fine") & labels.prediction_included]
    assert len(fine) == 18 and fine.n.sum() == 1513
    printed = json.loads((ROOT / "paper_values.json").read_text())["Table C.7"]
    assert SCORES["cohort_rows"](counts) == [row[:3] for row in printed]


def test_controlled_fits_and_time_ratios():
    rows = FITS["seed_rows"](DIAG)
    cling = rows[rows.method == "cling"]
    assert cling.K.eq(10).all() and cling.sweeps.eq(22000).all() and cling.reason.eq("three_blocks").all()
    times = rows.pivot(index="seed", columns="method", values="fit_seconds")
    assert times.mofa.gt(times.cling).all() and times.muvi.lt(times.cling).all()
    ratios = FITS["paired_ratios"](DIAG)
    assert ratios["mofa"] == pytest.approx((times.mofa / times.cling).median(), abs=1e-12)
    assert f"{ratios['mofa']:.2f}" == "5.38"
    results = FITS["diagnostics"](DIAG)
    pd.testing.assert_frame_equal(results, pd.read_csv(DIAG / "diagnostics-summary.csv"),
                                  rtol=1e-10, atol=1e-13)
    stability = results[results.metric == "loading_stability"].set_index("method")
    assert stability.n.eq(24).all()
    assert stability.reference_seed.to_dict() == {"cling": 24, "mofa": 0, "muvi": 0, "pca": 0}


@pytest.mark.parametrize("column", ["seed", "position", "block", "fit_seconds"])
def test_broken_time_pairing_is_rejected(tmp_path, column):
    rows = FITS["seed_rows"](DIAG)
    rows.loc[0, column] = -1
    rows.to_csv(tmp_path / "resources-by-seed.csv", index=False)
    with pytest.raises(ValueError):
        FITS["paired_ratios"](tmp_path)


def test_scored_widths_match_native_fits():
    components = pd.read_csv(STUDIES / "shared" / "single-cell-scores-by-seed.csv")
    components = components[components.dataset == "scnmt"].rename(columns={"fit_seed": "seed"})
    joined = components.merge(FITS["seed_rows"](DIAG), on=["method", "seed"], how="left", validate="many_to_one")
    assert joined.width.eq(joined.K).all() and joined.cells.eq(1518).all() and joined.batches.eq(24).all()
    assert joined.scib_metrics.eq("0.5.9").all()
