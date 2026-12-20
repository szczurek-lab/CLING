"""Independent checks for simulation numbers quoted in the article and Appendix B."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workflows.studies.simulations.controlled import summary  # noqa: E402


@pytest.fixture(scope="module")
def primary():
    raw = summary.read_attempts(summary.HERE / "attempts.csv")
    assert raw.groupby("role").size().to_dict() == {
        "primary": 7200, "additional ablation": 600, "prior sensitivity": 50,
    }
    assert len(raw) == 7850 and raw.status.eq("returned").sum() == 7825
    assert raw.loc[raw.status != "returned", ["condition", "method"]].drop_duplicates().values.tolist() == [
        ["B32", "mojitoo"]
    ]
    assert raw.loc[raw.status.eq("returned"), "fit_sha256"].str.fullmatch("[a-f0-9]{64}").all()
    return raw[raw.role == "primary"].copy()


def test_stopping_and_retention(primary):
    capped = primary[primary.reason == "cap"]
    assert capped.groupby("method").size().to_dict() == {
        "cling": 7, "cling_ard": 12, "mofa": 14, "multigrate": 4,
    }
    family = primary[primary.method.str.startswith("cling")]
    assert family.sweeps_or_epochs.between(4000, 48000).all()
    assert family.sweeps_or_epochs.mod(2000).eq(0).all()
    assert family.converged.eq(family.reason.ne("cap")).all()
    assert family.loc[family.reason.eq("cap"), "sweeps_or_epochs"].eq(48000).all()
    fallback = primary[primary.fallback.eq(True)]
    assert set(fallback.condition) == {"B32"}
    assert fallback.groupby("method").size().to_dict() == {"mofa": 16, "muvi": 25}
    assert fallback.K_raw.eq(0).all() and fallback.K_eff.eq(1).all()


def test_recovery_against_external_methods(primary):
    fits = primary[~primary.method.isin(["cling_ard", "cling_mgp"])]
    totals = fits.K_eff.eq(fits.true_K).groupby(fits.method).sum()
    assert totals[["cling", "mofa", "pca"]].tolist() == [946, 940, 936]
    assert len(fits.query("method == 'cling' and true_K == 10")) == 800
    means = fits.groupby(["condition", "method"])[["factor_recovery", "loading_jaccard"]].mean()
    winners = means.unstack("method")
    rho, jac = (winners[key].idxmax(axis=1) for key in ["factor_recovery", "loading_jaccard"])
    assert rho[rho != "cling"].to_dict() == {"B08": "mofa", "B36": "multigrate"}
    assert jac[jac != "cling"].to_dict() == {"B08": "mofa", "B32": "mofa"}
    assert (rho.eq("cling") & jac.eq("cling")).sum() == 37
    for metric, count in [("factor_recovery", 30), ("loading_jaccard", 34)]:
        all_methods = primary.groupby(["condition", "method"])[metric].mean().unstack()
        assert all_methods.idxmax(axis=1).eq("cling").sum() == count
    assert means.loc["B08"].loc[["cling", "mofa"]].round(5).values.tolist() == [
        [0.99421, 0.69578], [0.99457, 0.69637]
    ]
    assert means.loc["B20", "loading_jaccard"].loc[["cling", "mofa"]].round(3).tolist() == [0.918, 0.651]
    cauchy = means.loc["B32", "factor_recovery"].dropna()
    assert len(cauchy) == 5 and cauchy.agg(["min", "max"]).round(2).tolist() == [0.13, 0.32]


def test_linear_simulations(primary):
    linear = primary[primary.family == "Linear"]
    totals = linear.K_eff.eq(linear.true_K).groupby(linear.method).sum()
    assert totals[["cling", "pca", "mofa"]].tolist() == [300, 300, 299]
    metrics = ["factor_recovery", "loading_jaccard", "var_expl_total"]
    scores = linear.groupby("method")[metrics].mean()
    assert scores.loc[["cling", "mofa"]].round(3).values.tolist() == [
        [0.999, 0.872, 0.984], [0.847, 0.648, 0.984]
    ]
    assert round(scores.loc["pca", "var_expl_total"], 3) == 0.984
    k25 = linear[linear.true_K == 25].groupby("method")
    for method, count in [("cling", 25), ("cling_mgp", 13)]:
        assert k25.get_group(method).matched_pairs.eq(count).all()
    assert k25.loading_jaccard.mean().loc[["cling", "cling_mgp"]].round(3).tolist() == [0.876, 0.625]
    assert k25.K_eff.mean().loc["cling_ard"] == 1.08


def test_resource_comparisons(primary):
    scaling = primary[primary.family.eq("Scaling")]
    time = scaling.pivot(index=["N", "seed"], columns="method", values="fit_seconds")
    assert (time.cling < time.mofa).sum() == 98
    times = time.groupby("N").mean()
    assert times.muvi.lt(times.cling).all() and times.cling.lt(times.mofa).all()
    peak = scaling.groupby(["N", "method"]).peak_MiB.mean().unstack()
    assert peak.mofa.lt(peak.cling).all()
    assert times.cling.loc[[2000, 4000]].round().tolist() == [515, 1083]
    assert peak.cling.loc[[2000, 4000]].round().tolist() == [874, 1504]
    largest = time.loc[4000]
    assert round(largest.mofa.max() / 3600, 2) == 12.65
    trimmed = largest.drop(largest.mofa.idxmax())
    assert round((trimmed.mofa / trimmed.cling).median(), 2) == 9.90


def test_mismatched_host_rejected(tmp_path):
    raw = pd.read_csv(summary.HERE / "attempts.csv", dtype=str)
    raw.loc[0, "node"] = "other-node"
    raw.to_csv(tmp_path / "attempts.csv", index=False)
    with pytest.raises(ValueError, match="Unmatched"):
        summary.read_attempts(tmp_path / "attempts.csv")
