"""Cross-check the controlled GBM aggregate exports without reading individual records."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper
from text import gbm_sensitivity

SUMMARY = paper.GBM_SUMMARY
CATALOG = SUMMARY / "catalog"
STUDY = paper.STUDIES / "gbm"
SURVIVAL = STUDY / "survival" / "results"
VALIDATION = STUDY / "validation" / "all_methods"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def test_gbm_seeds_and_timing():
    scores = read(SUMMARY / "tidy.csv").set_index(["method", "seed"], verify_integrity=True).sort_index()
    assert set(scores.index) == {(m, seed) for m in paper.GBM_METHODS for seed in range(25)}
    timing = read(STUDY / "timing" / "results" / "timing-by-seed.csv").set_index(
        ["method", "seed"], verify_integrity=True).sort_index()
    assert timing.index.equals(scores.index)
    np.testing.assert_array_equal(timing.time_s, scores.wall_time_s)
    np.testing.assert_array_equal(timing.peak_mib, scores.peak_rss_mb)
    assert timing.groupby(["method", "position"]).size().tolist() == [5] * 25
    assert timing.groupby("seed").position.nunique().tolist() == [5] * 25
    # All published means and sample SDs come from the same five-method experiment.
    for name in ("mean", "sd"):
        stored = read(SUMMARY / f"summary_{name}.csv").set_index("method")
        actual = scores[stored.columns].groupby("method").agg("mean" if name == "mean" else "std")
        np.testing.assert_allclose(actual.loc[stored.index], stored, rtol=0, atol=1e-10)


def test_reference_and_checkpoints():
    cling = read(SUMMARY / "tidy.csv").query("method == 'cling'").set_index("seed")
    assert cling.final_elbo.idxmax() == 6 and cling.K_eff.eq(27).all() and cling.qualified.eq(True).all()
    log = read(CATALOG / "convergence.csv")
    assert len(log) - 25 == 872
    for seed, fit in cling.iterrows():
        trace = log[log.seed == seed]
        assert trace.sweep.tolist() == list(range(0, int(fit.n_iterations) + 1, 250))
        assert trace.iloc[-1].elbo == fit.final_elbo and trace.iloc[-1].retained == fit.K_eff
    medoids = read(SUMMARY / "medoids.csv").query("medoid").set_index("method")
    assert medoids.seed.to_dict() == {"cling": 13, "mofa": 15, "muvi": 15, "pca": 20, "sofa": 11}


def test_gbm_contrasts_and_residual_decoding():
    tests = paper.gbm_tests()
    stored = read(SUMMARY / "stats_tests.csv").set_index(["metric", "method"], verify_integrity=True)
    assert len(tests) == len(stored) == 24
    np.testing.assert_allclose(tests, stored.loc[tests.index, tests.columns], rtol=0, atol=1e-12)
    assert tests.at[("assocmax_mgmt", "muvi"), "q_bh"] > 0.05
    assert tests.at[("decode_balacc_mgmt", "pca"), "q_bh"] < 0.05
    assert tests.at[("decode_balacc_mgmt", "muvi"), "q_bh"] == 1.
    scores = read(SUMMARY / "tidy.csv")
    for field in ("assocmax_gcimp", "assocmax_methylation_status"):
        values = scores.pivot(index="seed", columns="method", values=field)
        assert values[["mofa", "muvi", "pca"]].lt(values.cling, axis=0).all().all()
    residual = read(paper.SHARED / "gbm-non-gcimp-decoding.csv").set_index(["method", "mode"])
    for mode in ("full", "single"):
        actual = scores.groupby("method")[f"non_gcimp_{mode}"].agg(["mean", "std"])
        stored = residual.xs(mode, level="mode")[["mean_balanced_accuracy", "seed_sd"]]
        np.testing.assert_allclose(actual.loc[stored.index], stored)
        assert actual["mean"].idxmax() == "cling"


def test_second_pattern_and_sample_sd():
    contrasts = read(paper.CONTRAST)
    summary = read(CATALOG / "methylation_program_contrast_summary.csv").set_index("method_key")
    eligible = (contrasts.second_gcimp < .1) & (contrasts.second_idh1 < .1) & (contrasts.second_meth >= .4)
    assert eligible.equals(contrasts.second_program)
    assert (eligible & contrasts.abs_orth_r.le(.10)).equals(contrasts.orthogonal)
    counts = {"cling": 25, "mofa": 23, "muvi": 2, "pca": 0, "sofa": 25}
    for method, count in counts.items():
        group = contrasts[contrasts.method_key == method]
        detected = group[group.second_program]
        assert len(detected) == summary.at[method, "n_found"] == count
        if count:
            np.testing.assert_allclose(
                [detected.second_meth.std(), detected.abs_orth_r.std()],
                summary.loc[method, ["second_meth_sd", "abs_r_sd"]].astype(float),
            )
        if method == "cling":
            assert group.axis_factor.eq("factor_2").all() and group.second_factor.eq("factor_15").all()
            assert group.abs_orth_r.max() < .014


def test_catalog_and_age():
    taxonomy = read(paper.CATALOG)
    assert taxonomy.category.value_counts().to_dict() == {"biological": 8, "batch": 7, "program": 11, "residual": 1}
    variance = read(CATALOG / "figure_C15.csv")
    assert variance.sort_values("rank").iloc[0].factor == 1
    assert variance.sort_values("rank").iloc[0].category == "batch"
    tests = read(CATALOG / "figure_C16.csv")
    assert len(tests) == 27 * 9
    np.testing.assert_allclose(false_discovery_control(tests.p), tests.q)
    age = read(CATALOG / "age.csv").set_index("factor").loc[[2, 15]]
    assert age.n_age.eq(277).all() and age.n_complete.eq(275).all()
    assert age.spearman_complete.round(2).tolist() == [-.19, -.33]
    assert age.partial_spearman.round(2).tolist() == [-.03, -.31]
    scores = pd.read_csv(paper.ASSOCIATIONS, sep="\t", index_col=0)
    np.testing.assert_allclose(age.ranked_age_score_adj_R2, scores.loc[["factor_2", "factor_15"], "AGE"])
    ranks = read(CATALOG / "factor15_genes.csv").set_index("gene")
    assert ranks.loc[["HOXD11", "SOX17", "FOXD3", "VAX1"], "rank"].tolist() == [1, 7, 8, 11]
    boxes = read(CATALOG / "boxplots.csv").query("factor == 5").set_index("level")
    for field, lowest in [("transcriptional_subtype", "Mesenchymal"), ("methylation_status", "CL_1")]:
        assert boxes.loc[boxes.covariate == field, "median"].idxmin() == lowest


def test_enrichment_and_loading_recovery():
    scores = read(SUMMARY / "gsea" / "gsea_long.csv")
    assert len(scores) == 27 * 50 and scores.seed.eq(6).all()
    emt = scores[(scores.term == "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION") & (scores.fdr_q < .05)]
    assert sorted(emt.factor_idx) == [2, 5, 8, 10, 12, 20]
    assert emt.loc[emt.NES.abs().idxmax(), "factor_idx"] == 8
    matches = read(CATALOG / "loading_matches.csv").set_index(["factor", "seed"], verify_integrity=True)
    assert len(matches) == 27 * 24 and 6 not in matches.index.get_level_values("seed")
    recovered = matches.abscos.ge(.8).groupby("factor").sum()
    assert (recovered == 24).sum() == 24 and recovered.loc[[18, 26, 27]].eq(1).all()
    for row in read(CATALOG / "loading_stability_cling_summary.csv").itertuples():
        k = int(row.target.split("_")[1])
        values = matches.loc[k].abscos
        assert row.n_found == recovered[k]
        np.testing.assert_allclose([row.mean_abscos, row.sd_abscos, row.min_abscos],
                                   [values.mean(), values.std(ddof=1), values.min()])


def test_survival_cohorts_and_splits():
    survival = read(SURVIVAL / "per_fit.csv")
    assert len(survival) == 125
    for field, n in {"n_all": 278, "labelled": 275, "n_followup": 276, "events": 223, "n_labelled_survival": 274}.items():
        assert survival[field].eq(n).all()
    exact = survival[survival.method.isin(["cling", "sofa"])]
    assert exact.gcimp_factor_mixture_vs_gcimp_accuracy.eq(1).all() and exact.minority_label_mismatches.eq(0).all()
    cling = survival.query("method == 'cling'").set_index("seed")
    assert cling.minority_arm_hr_age_n.eq(276).all() and cling.minority_arm_hr_age.round(2).eq(.54).all()
    assert cling.loc[[6, 23], "gcimp_factor_median_p"].round(3).tolist() == [.059, .093]
    assert f"{cling.at[6, 'gcimp_factor_mixture_p']:.2e}" == "1.02e-05"
    reference = read(SURVIVAL / "reference.csv").iloc[0]
    assert reference.label_hr_age_n == 274 and round(reference.label_hr_age, 2) == .53
    assert round(reference.second_hr_age_axis_p, 2) == .88
    assert reference.idh1_labelled == 232 and reference.idh1_missing == 46
    assert round(reference.idh1_cv_balanced_accuracy, 3) == .998
    assert (reference.idh1_mutant_predictions, reference.idh1_wildtype_predictions) == (1, 45)


def test_validation_and_mgmt_retention_direction():
    grid = read(VALIDATION / "validation-grid.csv")
    assert len(grid) == 16
    defaults = grid[grid.prior_variant.isna()].pivot(index="method", columns="requested_K", values="validation_MSE")
    assert (defaults[30] < defaults[15]).all() and round(defaults.at["cling", 30], 3) == .493
    settings = grid.query("method == 'cling'")
    chosen = settings.loc[settings.validation_MSE.idxmin()]
    assert (chosen.requested_K, chosen.prior_variant, round(chosen.validation_MSE, 3)) == (30, "default_alpha", .490)
    molecular = read(VALIDATION / "molecular-performance.csv")
    selected = molecular.query("method == 'cling_validation_prior' and model == 'one'")
    r2 = selected.pivot(index="outcome", columns="section", values="frozen_axis_test_adjusted_R2")
    assert r2.loc[["G_CIMP_METHYLATION", "SECONDARY_METHYLATION"], "platform_test"].round(3).tolist() == [.737, .769]
    sensitivity = read(paper.GBM_THRESHOLDS / "threshold-molecular.csv")
    mgmt = sensitivity.query("method == 'cling' and model == 'all' and outcome == 'MGMT_STATUS'")
    f1 = mgmt.pivot(index="section", columns="threshold", values="macro_F1")
    assert set(f1.index) == {"test", "platform_test"}
    assert (f1[0] > f1[.01]).all()
    assert len(gbm_sensitivity.check()) == 90


def test_private_input_adapter_keeps_bundle_offline(tmp_path, monkeypatch):
    folder = tmp_path / "gbm/private/6"
    folder.mkdir(parents=True)
    fit = folder / "cling.npz"
    monkeypatch.setenv("GBM_RUN", str(tmp_path))
    monkeypatch.setenv("CLING_CHECK_BUNDLE", "1")
    assert paper.controlled_gbm_fit() is None
    monkeypatch.delenv("CLING_CHECK_BUNDLE")
    np.savez(fit, Z=np.zeros((278, 27)), samples=np.arange(278))
    monkeypatch.setenv("GBM_DATA", str(tmp_path))
    assert paper.controlled_gbm_fit() == fit.resolve()
    _, results, _, processed = paper.private_figure_inputs(fit, tmp_path / "scratch")
    link = results / "cling" / "seed6.npz"
    assert link.is_symlink() and link.resolve() == fit.resolve() and processed == tmp_path.resolve()


def test_private_gbm_check_validates_fit_and_annotations(tmp_path, monkeypatch):
    monkeypatch.setenv("CLING_REQUIRE_GBM", "1")
    monkeypatch.setenv("CLING_CHECK_BUNDLE", "0")
    monkeypatch.delenv("GBM_RUN", raising=False)
    monkeypatch.delenv("GBM_DATA", raising=False)
    with pytest.raises(ValueError, match="requires GBM_RUN and GBM_DATA"):
        paper.controlled_gbm_fit()

    folder = tmp_path / "gbm"
    fit = folder / "private/6/cling.npz"
    fit.parent.mkdir(parents=True)
    np.savez(fit, Z=np.zeros((278, 27)), samples=np.arange(278))
    digest = hashlib.sha256(fit.read_bytes()).hexdigest()
    (folder / "manifest.csv").write_text(
        f"method,seed,embedding,embedding_sha\ncling,6,private/6/cling.npz,{digest}\n"
    )
    monkeypatch.setenv("GBM_RUN", str(tmp_path))
    monkeypatch.setenv("GBM_DATA", str(tmp_path))
    (tmp_path / "covariates.tsv").write_text("test data")
    with pytest.raises(FileNotFoundError, match="labels.tsv"):
        paper.controlled_gbm_fit()
    (tmp_path / "labels.tsv").write_text("test data")
    assert paper.controlled_gbm_fit() == fit
    fit.write_bytes(b"modified")
    with pytest.raises(ValueError, match="manifest"):
        paper.controlled_gbm_fit()


def test_secondary_gsea_uses_fixed_permutation_seed_across_fits():
    secondary = read(SUMMARY / "gsea" / "secondary_by_seed.csv")
    assert len(secondary) == 25 * 50
    assert secondary.groupby("fit_seed").term.nunique().to_dict() == {i: 50 for i in range(25)}
    assert secondary.permutation_seed.eq(6).all() and secondary.permutations.eq(10000).all()
    assert secondary.second_factor.eq(15).all()
    primary = read(SUMMARY / "gsea" / "gsea_long.csv").query("factor_idx == 15").set_index("term")
    reference = secondary.query("fit_seed == 6").set_index("term").loc[primary.index]
    np.testing.assert_allclose(reference[["NES", "fdr_q"]], primary[["NES", "fdr_q"]])
    hits = secondary.query("fdr_q < .05")
    assert hits.term.eq("HALLMARK_SPERMATOGENESIS").all()
    assert sorted(hits.fit_seed) == [6, 9]
