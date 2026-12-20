"""Regression checks for the paired tests behind Figures 1 and 2."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workflows.studies.simulations.controlled import statistics_sim as sim  # noqa: E402


@pytest.fixture(scope="module")
def comparisons():
    return sim.compute()


def test_bh_families_use_all_eligible_contrasts(comparisons):
    families = defaultdict(list)
    for row in comparisons:
        families[row["parameter"], row["metric"]].append(row)
        assert row["n_pairs"] == 25
        assert row["comparator"] != "multigrate" or row["metric"] == "factor_recovery"
        assert row["condition"] != "B32" or row["comparator"] != "mojitoo"
    assert len(comparisons) == 298
    assert Counter(map(len, families.values())) == {28: 3, 24: 3, 20: 3, 16: 3, 19: 1, 15: 1}
    for group in families.values():
        assert len({r["condition"] for r in group}) == 4
        expected = false_discovery_control([r["raw_p"] for r in group], method="bh")
        np.testing.assert_allclose([r["q_BH"] for r in group], expected, rtol=1e-12)


def test_starred_pairs_and_directions(comparisons):
    brackets = sim.figure_comparisons(comparisons)
    assert len({(r["condition"], r["metric"]) for r in brackets}) == len(brackets) == 56
    plotted = [r for r in comparisons if r["plot"]]
    linear = [r for r in plotted if r["figure"] == 1]
    assert len(linear) == 24
    assert all(r["comparator"] == "cling_mgp" and r["larger_signed_rank_sum"] == "CLING"
               and r["q_BH"] < 0.01 for r in linear)
    # The mean score reverses the signed ranks in these four cells.
    reversals = {(r["condition"], r["metric"]) for r in linear if r["opposite_mean_direction"]}
    assert reversals == {("B14", "factor_recovery"), ("B21", "factor_recovery"),
                         ("B22", "factor_recovery"), ("B21", "loading_jaccard")}
    external = [r for r in comparisons if r["external"] and r["figure"] == 1]
    assert len(external) == 24
    assert all(r["comparator"] == "mofa" and r["q_BH"] < 0.01 for r in external)
    stress = [r for r in plotted if r["figure"] == 2]
    assert Counter("ns" if r["q_BH"] >= .05 else r["larger_signed_rank_sum"]
                   for r in stress) == {"CLING": 25, "Multigrate": 1, "ns": 6}
    assert {(r["condition"], r["metric"]) for r in stress if r["q_BH"] < .05
            and r["larger_signed_rank_sum"] == "Multigrate"} == {("B36", "factor_recovery")}


@pytest.mark.parametrize("issue", ["duplicate", "missing", "nan", "wrong_seed", "missing_embedding"])
def test_invalid_pairs_are_not_silently_discarded(tmp_path, issue):
    with sim.ATTEMPTS.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next(r for r in rows if r["condition"] == "B13" and r["method"] == "cling")
    if issue == "duplicate":
        rows.append(row)
    elif issue == "missing":
        rows.remove(row)
    elif issue == "nan":
        row["factor_recovery"] = "nan"
    elif issue == "wrong_seed":
        row["seed"] = "25"
    else:
        row["status"] = "no_embedding"
    path = tmp_path / "attempts.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Duplicate|Missing|Invalid|Unexpected"):
        sim.compute(path)
