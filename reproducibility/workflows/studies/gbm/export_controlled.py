"""Export only aggregate GBM results from a completed controlled run.

Run from a private workspace with the run directory as the first argument.
Supply a separate, empty destination directory. Review before copying
the exports into the corresponding locations under reproducibility/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = {"cling": "CLING", "mofa": "MOFA", "muvi": "MuVI", "pca": "PCA", "sofa": "SOFA"}
LABELS = ["transcriptional_subtype", "methylation_status", "gcimp", "mgmt"]
SEEDS = list(range(25))
REFERENCE = 6


def read(source, fields):
    frame = pd.read_csv(source, float_precision="round_trip")
    return frame[fields.split() if isinstance(fields, str) else fields].copy()


def write(frame, dest, index=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest, index=index, sep="\t" if dest.suffix == ".tsv" else ",")


def require_grid(frame, methods, seeds):
    expected = pd.MultiIndex.from_product([methods, seeds], names=["method", "seed"])
    actual = frame.set_index(["method", "seed"], verify_integrity=True).index
    if not expected.sort_values().equals(actual.sort_values()):
        raise ValueError("Incomplete GBM method/seed grid")


def contrast(frame, catalog):
    """Figure 4 uses sample SD over detected seeds for strength and |r|."""
    by_seed = frame[["seed", "method", "axis_factor", "axis_gcimp", "axis_meth", "second_factor",
                     "second_meth", "second_gcimp", "second_idh1", "orth_r", "abs_orth_r",
                     "K_eff", "second_program", "orthogonal"]].copy()
    by_seed["method_key"] = by_seed.method
    by_seed["method"] = by_seed.method.map(METHODS)
    for col in ["axis_factor", "second_factor"]:
        by_seed[col] = by_seed[col].map(lambda v: f"factor_{int(v)}" if pd.notna(v) and v > 0 else "")
    write(by_seed, catalog / "methylation_program_contrast.csv")
    rows = []
    for key, name in METHODS.items():
        fit = by_seed[by_seed.method_key == key]
        found = fit[fit.second_program]
        rows.append(dict(method=name, method_key=key, n_seeds=len(fit), semi_supervised=key == "sofa",
                         axis_meth_mean=fit.axis_meth.mean(), axis_meth_sd=fit.axis_meth.std(),
                         found_rate=len(found) / len(fit), n_found=len(found),
                         second_meth_mean=found.second_meth.mean(), second_meth_sd=found.second_meth.std(),
                         abs_r_mean=found.abs_orth_r.mean(), abs_r_sd=found.abs_orth_r.std(),
                         n_orthogonal=fit.orthogonal.sum()))
    write(pd.DataFrame(rows), catalog / "methylation_program_contrast_summary.csv")


def figures(check, summary, scores):
    primary = check / "primary"
    hallmark = check / "hallmark"
    catalog = summary / "catalog"
    contrast(scores, catalog)
    a = read(primary / "all_associations.csv", ["method", "seed", "factor", "TSS", *LABELS,
             "idh1", "SEX", "AGE", "OS_MONTHS", "KARNOFSKY_PERFORMANCE_SCORE"])
    a = a[(a.method == "cling") & (a.seed == REFERENCE)].sort_values("factor")
    if a.factor.tolist() != list(range(1, 28)):
        raise ValueError("Expected the 27 retained reference factors")
    a.index = [f"factor_{v}" for v in a.factor]
    write(a.drop(columns=["method", "seed", "factor"]), catalog / "seed6_assoc.tsv", index=True)

    taxonomy = read(hallmark / "taxonomy.csv",
                    "factor category molecular adj_r2 TSS expression methylation strongest_hallmark NES fdr_q")
    if sorted(taxonomy.factor) != a.factor.tolist():
        raise ValueError("Unexpected factors in the GBM taxonomy")
    records = []
    for t in taxonomy.itertuples():
        dominant = "expression" if t.expression > t.methylation else "methylation"
        view_r2 = max(t.expression, t.methylation)
        if t.category == "biological":
            identity = f"{t.molecular} (R²={t.adj_r2:.2f})"
        elif t.category == "batch":
            identity = f"TSS (R²={t.TSS:.2f})"
        else:
            identity = "—"
        top = (f"{t.strongest_hallmark.removeprefix('HALLMARK_')} ({t.NES:+.1f}, q={t.fdr_q:.3g})"
               if pd.notna(t.strongest_hallmark) else "n.s.")
        records.append([f"factor_{t.factor}", t.category, identity, f"{dominant} ({view_r2:.1%})", top, view_r2])
    write(pd.DataFrame(records, columns=["factor", "category", "identity / top covariate", "dominant view",
                                        "top Hallmark (NES, FDR)", "max_view_R2"]),
          catalog / "factor_catalog_cling_seed6.csv")

    gsea = read(hallmark / "gsea.csv", "seed factor term NES nom_p fdr_q tag")
    if not gsea.seed.eq(REFERENCE).all() or gsea.groupby("factor").term.nunique().tolist() != [50] * 27:
        raise ValueError("Expected the complete reference Hallmark grid")
    gsea["method"] = "cling"
    gsea["factor_idx"] = gsea.factor
    gsea["factor"] = "factor_" + gsea.factor.astype(str)
    write(gsea.rename(columns={"tag": "tag_pct"}), summary / "gsea" / "gsea_long.csv")
    # File 25 is a higher-permutation recheck of the same reference fit, not a 26th fit.
    secondary = []
    for seed in SEEDS:
        panel = read(check / "supplemental" / f"secondary-{seed}.csv",
                     "fit_seed second_factor orientation permutation_seed permutations term NES fdr_q es")
        if (len(panel) != 50 or set(panel.term) != set(gsea.term) or not panel.fit_seed.eq(seed).all()
                or not panel.permutation_seed.eq(REFERENCE).all() or not panel.permutations.eq(10000).all()):
            raise ValueError(f"Incomplete or inconsistent secondary Hallmark panel for seed {seed}")
        secondary.append(panel)
    write(pd.concat(secondary, ignore_index=True), summary / "gsea" / "secondary_by_seed.csv")
    genes = read(primary / "top_genes.csv", "view factor gene rank")
    write(genes.query("view == 'methylation' and factor == 15 and rank <= 30"), catalog / "factor15_genes.csv")
    for folder, name, columns in [
        (primary, "boxplots", "factor covariate level n mean sd q1 median q3"),
        (primary, "convergence", "seed sweep elbo block retained"),
        (hallmark, "figure_C15", "factor category molecular adj_r2 TSS expression methylation total "
         "strongest_hallmark NES fdr_q hierarchy order rank fraction_of_factor_sum cumulative"),
        (primary, "figure_C16", "covariate factor n spearman p q"),
        (primary, "all_factor_pairs", "factor_a factor_b r expression_cos methylation_cos"),
        (primary, "age", "factor n_age n_complete spearman_all spearman_complete partial_spearman ranked_age_score_adj_R2"),
    ]:
        write(read(folder / f"{name}.csv", columns), catalog / f"{name}.csv")


def primary_tables(check, summary, study):
    primary = check / "primary"
    base = ("method seed K_max K_eff var_expl_total fit_seconds peak_mib position qualified reason steps final_elbo "
            "factor_factor_maxcorr var_expr var_meth n_batch_flagged max_tss_assoc non_gcimp_full non_gcimp_single")
    fields = base.split() + [f"{stat}_{label}" for label in LABELS for stat in
                             ["decode_balacc", "decode_f1", "assocmax", "ari", "nmi"]]
    fields += ("axis_factor axis_gcimp axis_meth second_factor second_meth second_gcimp second_idh1 "
               "orth_r abs_orth_r second_program orthogonal").split()
    scores = read(primary / "by_seed.csv", fields + ["node"])
    require_grid(scores, METHODS, SEEDS)
    if scores.node.isna().any() or not scores.groupby("seed").node.nunique().eq(1).all():
        raise ValueError("Methods within one seed must use the same node")
    if (set(scores.position) != set(range(5)) or not scores.groupby(["method", "position"]).size().eq(5).all()
            or scores.duplicated(["seed", "position"]).any()):
        raise ValueError("Unbalanced GBM order")
    scores = scores.drop(columns="node")
    cling = scores.query("method == 'cling'").set_index("seed")
    if cling.final_elbo.idxmax() != REFERENCE or not cling.qualified.eq(True).all():
        raise ValueError("GBM reference fit or convergence status changed")
    tidy = scores.drop(columns=fields[fields.index("axis_factor"):]).rename(
        columns={"fit_seconds": "wall_time_s", "peak_mib": "peak_rss_mb", "steps": "n_iterations"})
    write(tidy, summary / "tidy.csv")
    totals = tidy.drop(columns=["position", "qualified", "reason", "seed", "final_elbo", "n_iterations"]).groupby("method")
    write(totals.mean().reset_index(), summary / "summary_mean.csv")
    write(totals.std().reset_index(), summary / "summary_sd.csv")
    write(read(primary / "table_C12.csv",
               "metric method n_pairs median_diff mean_diff wilcoxon_p positive ties q_bh stars"),
          summary / "stats_tests.csv")
    write(read(primary / "medoids.csv", "method seed mean_assignment medoid"), summary / "medoids.csv")
    timing = scores[["method", "seed", "position", "fit_seconds", "peak_mib", "steps"]].rename(
        columns={"fit_seconds": "time_s", "steps": "iterations"})
    write(timing, study / "timing" / "results" / "timing-by-seed.csv")
    shared = study.parent / "shared"
    residual = scores.melt(id_vars=["method", "seed"], value_vars=["non_gcimp_full", "non_gcimp_single"],
                           var_name="mode", value_name="balanced_accuracy")
    residual["mode"] = residual["mode"].str.removeprefix("non_gcimp_")
    result = residual.groupby(["method", "mode"]).balanced_accuracy.agg(["mean", "std", "size"]).reset_index()
    result.columns = ["method", "mode", "mean_balanced_accuracy", "seed_sd", "fits"]
    write(result, shared / "gbm-non-gcimp-decoding.csv")

    # Each reference loading takes its own closest match. Two distinct reference
    # loadings can match the same fitted factor.
    matches = read(primary / "loading_matches.csv", "seed factor matched_idx signed_cos abscos")
    if not np.allclose(matches.abscos, matches.signed_cos.abs()) or matches.duplicated(["seed", "factor"]).any():
        raise ValueError("Inconsistent best matches for reference loadings")
    write(matches, summary / "catalog" / "loading_matches.csv")
    selected = read(primary / "table_C13.csv", "factor selected").query("selected").factor
    rows = []
    for factor, block in matches.groupby("factor"):
        if sorted(block.seed) != sorted(set(SEEDS) - {REFERENCE}):
            raise ValueError("Incomplete loading matches")
        if factor in selected.values:
            x = block.abscos
            rows.append([f"factor_{factor}", len(x), (x >= .8).sum(), x.mean(), x.std(), x.min()])
    write(pd.DataFrame(rows, columns=["target", "n_seeds", "n_found", "mean_abscos", "sd_abscos", "min_abscos"]),
          summary / "catalog" / "loading_stability_cling_summary.csv")
    clinical = ("method seed gcimp_factor n_all labelled all_minority_n all_minority_high "
                "gcimp_factor_mixture_vs_gcimp_accuracy n_followup events gcimp_factor_minority_n minority_events "
                "mixture_refit_disagreements n_labelled_survival minority_label_mismatches gcimp_factor_mixture_p "
                "gcimp_factor_median_p gcimp_factor_c_factor gcimp_factor_c_split score_sign_to_gcimp").split()
    clinical += [name + suffix for name in ["minority_arm_hr", "minority_arm_hr_age", "per_sd_hr_gcimp_direction",
                                            "per_sd_hr_age"] for suffix in ["", "_low", "_high", "_p", "_n"]]
    survival = read(primary / "survival.csv", clinical)
    require_grid(survival, METHODS, SEEDS)
    write(survival, study / "survival" / "results" / "per_fit.csv")
    info = json.loads((primary / "summary.json").read_text())
    clinical_fields = ["reference_seed", "reference_K", "gcimp_factor", "second_factor",
                       "idh1_labelled", "idh1_missing", "idh1_mutant_predictions", "idh1_wildtype_predictions",
                       "idh1_cv_balanced_accuracy", "idh1_cv_sd"]
    clinical_fields += [name + suffix for name in ("label_hr_age", "second_hr_age_axis")
                        for suffix in ("", "_low", "_high", "_p", "_n")]
    clinical_fields += [f"{group}_risk_{month}" for group in ("minority", "remaining") for month in range(0, 121, 12)]
    write(pd.DataFrame([{k: info[k] for k in clinical_fields}]), study / "survival" / "results" / "reference.csv")
    figures(check, summary, scores)


def sensitivity(check, summary, study):
    columns = ("setting seed qualified K_max K_eff assocmax_gcimp assocmax_methylation_status second_meth "
               "second_gcimp second_idh1 abs_orth_r second_program orthogonal")
    raw = read(check / "sensitivity" / "by_seed.csv", columns)
    data = raw[raw.seed < 10].copy()
    if not data.qualified.eq(True).all():
        raise ValueError("Incomplete sensitivity convergence")
    primary = read(check / "primary" / "by_seed.csv", columns + " method")
    primary = primary.query("method == 'cling' and seed < 10").drop(columns="method").set_index("seed").sort_index()
    baseline = data.query("setting == 'gbm'").set_index("seed").sort_index()
    pd.testing.assert_frame_equal(primary, baseline, check_dtype=False, atol=1e-12, rtol=0.)
    write(data, summary / "sensitivity_by_seed.csv")
    groups = {"kmax": {"Kmax30": "gbm", "Kmax50": "K50", "Kmax75": "K75"},
              "shrinkage": {"1.03": "e103", "1.05": "e105", "1.11": "e111", "1.20": "gbm",
                            "1.47": "e147", "2.10": "e210", "3.10": "e310"}}
    for kind, settings in groups.items():
        rows = {}
        for label, key in settings.items():
            block = data[data.setting == key]
            if sorted(block.seed) != list(range(10)):
                raise ValueError(f"{label} lacks ten matched initializations")
            values = {}
            for field in ["K_eff", "assocmax_gcimp", "assocmax_methylation_status", "second_meth", "abs_orth_r"]:
                n = 1 if field == "K_eff" else 3
                values[field] = f"{block[field].mean():.{n}f} +/- {block[field].std():.{n}f}"
            rows[f"{label} (n=10)"] = values
        write(pd.DataFrame(rows).rename_axis("criterion").reset_index(), summary / f"{kind}_compare.csv")

    counts = read(check / "primary" / "thresholds_by_seed.csv", "method seed threshold K_kept")
    counts = counts.query("method == 'cling' and threshold > 0").drop(columns="method")
    write(counts.rename(columns={"K_kept": "retained"}), study.parent / "shared" / "gbm-cling-factor-counts.csv")
    assoc = read(check / "primary" / "thresholds.csv", "method threshold n mean_retained sd_retained "
                 "mean_max_gcimp mean_max_methylation n_second_detected n_fallback")
    write(assoc.rename(columns={"n": "fits"}), study.parent / "shared" / "gbm-retained-thresholds.csv")


def validation(source, study):
    outcomes = source / "validation" / "outcomes"
    thresholds = source / "check" / "retention" / "validation"
    validation_dir = study / "validation"
    columns = "method outcome section model n factor train_eta2 frozen_axis_test_eta2 frozen_axis_test_adjusted_R2 macro_F1"
    for folder, target, name, fields in [
        (outcomes, "all_methods", "molecular-performance", columns),
        (outcomes, "all_methods", "validation-grid", "method requested_K retained_K validation_MSE sweeps converged prior_variant"),
        (thresholds, "cutoff_sensitivity", "threshold-molecular", "threshold " + columns),
        (thresholds, "cutoff_sensitivity", "threshold-ranks", "threshold selected usable fallback kept_1based constant_train_axes"),
    ]:
        write(read(folder / f"{name}.csv", fields), validation_dir / target / f"{name}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path, help="New or empty destination directory")
    args = parser.parse_args()
    if args.destination.exists() and any(args.destination.iterdir()):
        parser.error("Choose an empty export directory")
    summary = args.destination / "workflows" / "benchmarks" / "real_gbm" / "results" / "summary"
    study = args.destination / "workflows" / "studies" / "gbm"
    check = args.run / "gbm" / "check"
    primary_tables(check, summary, study)
    sensitivity(check, summary, study)
    validation(args.run, study)


if __name__ == "__main__":
    main()
