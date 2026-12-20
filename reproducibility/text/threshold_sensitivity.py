"""Check the numerical statements in Appendix D against the saved CLING results.

Thresholds in the input files are fractions. A threshold of zero denotes all fitted
factors. The full-cohort GBM fits and the patient-level validation fit are separate.
"""
from pathlib import Path

import pandas as pd

STUDIES = Path(__file__).resolve().parents[1] / "workflows" / "studies"
CUTS = (0, 0.0025, 0.005, 0.01, 0.02, 0.05)
LOW = CUTS[1:4]


def read(folder, name):
    return pd.read_csv(folder / name, float_precision="round_trip")


def by_cut(data, index, value, column="cut", cuts=CUTS):
    """Align the same fits across thresholds, rejecting missing or duplicate rows."""
    wide = data.pivot(index=index, columns=column, values=value).sort_index()
    if tuple(wide.columns) != cuts or wide.isna().any().any():
        raise ValueError(f"Incomplete threshold records for {value}. Expected {cuts}.")
    return wide


def factor_checks(factors, fit, views, counts):
    """Compare the identities and counts under each cut directly with the factor data."""
    shares = factors.set_index([*fit, "factor"], verify_integrity=True)[views].sort_index()
    if shares.isna().any().any():
        raise ValueError("Missing single-factor explained variance.")
    best = shares.max(axis=1)
    masks = {cut: best.ge(cut) if cut else pd.Series(True, index=best.index) for cut in CUTS}
    derived = pd.DataFrame({cut: mask.groupby(level=fit).sum() for cut, mask in masks.items()})
    return best, [
        ("Factor-level counts match every recorded fit and threshold", derived.equals(counts), True),
        ("Same factors in each fit at 0.25, 0.5 and 1%", all(masks[c].equals(masks[0.01]) for c in LOW), True),
    ]


def simulations():
    folder = STUDIES / "simulations" / "controlled"
    scores = read(folder, "retention.csv")
    scores["cut"] = scores.threshold_pct / 100
    factors = read(folder, "factors.csv")
    fit = ["block"]
    counts = by_cut(scores, fit, "retained")
    truth = by_cut(scores, fit, "true_K")
    exact = counts.eq(truth).sum()
    recorded = read(folder, "attempts.csv").query("method == 'cling' and family == 'Linear'")
    recorded = recorded.set_index("block", verify_integrity=True).sort_index()
    if not counts[0.01].equals(recorded.K_eff.astype(int)) or not truth[0.01].equals(recorded.true_K):
        raise ValueError("Threshold data and the Figure 1 benchmark disagree")
    under = truth.loc[counts[0.02] < truth[0.02], 0.02]
    best, checks = factor_checks(factors, fit, ["r2_view0", "r2_view1", "r2_view2"], counts)
    kept, excluded = best[best >= 0.01], best[best < 0.01]
    seeds = recorded.groupby("condition").seed.nunique()
    checks.extend([
        ("Number of simulated fits", len(counts), 300),
        ("Settings with 25 distinct seeds", int(seeds.eq(25).sum()), 12),
        ("Unfiltered fits with 30 factors", int(counts[0].eq(30).sum()), 300),
        ("Correct counts at 0.25, 0.5, 1, 2 and 5%", tuple(exact.loc[list(CUTS[1:])]), (300, 300, 300, 289, 196)),
        ("Underestimates at 2%, all at K = 20 or 25", (len(under), bool(under.isin([20, 25]).all())), (11, True)),
        ("Total, retained and excluded factors at 1%", (len(best), len(kept), len(excluded)), (9000, 3625, 5375)),
        ("Largest excluded single-factor explained variance (%)", f"{100 * excluded.max():.5f}", "0.03432"),
        ("Smallest retained strongest-view explained variance (%)", f"{100 * kept.min():.2f}", "1.67"),
        ("Minimum retained share divided by maximum excluded share (rounded)", round(kept.min() / excluded.max()), 49),
    ])
    for value, label in [("factor_recovery", "Mean absolute Spearman correlation"),
                         ("loading_jaccard", "Jaccard index")]:
        values = by_cut(scores, fit, value)
        checks.extend([
            (f"{label} at 1% matches Figure 1", (values[0.01] - recorded[value]).abs().lt(1e-11).all(), True),
            (f"{label} unchanged at 1% versus all factors", (values[0] - values[0.01]).abs().lt(1e-11).all(), True),
        ])
    return checks


def pbmc():
    folder = STUDIES / "pbmc" / "threshold_sensitivity"
    cuts = read(folder, "cuts.csv")
    types = read(folder, "types.csv").set_index("cell_type", verify_integrity=True)
    counts = by_cut(cuts, "seed", "factors")
    best, checks = factor_checks(read(folder, "factors.csv"), ["seed"], ["r2_atac", "r2_rna"], counts)
    excluded = best[best < 0.01]
    checks.extend([
        ("Cells and fitted seeds", (int(types.cells.sum()), len(counts)), (12012, 25)),
        ("Two rarest cell types", tuple(types.cells.nsmallest(2).index), ("Platelet", "DC")),
        ("Factors per fit at all six thresholds", counts.eq([30, 12, 12, 12, 3, 1]).all().all(), True),
        ("Eighteen factors excluded in each fit at 1%", excluded.groupby(level="seed").size().eq(18).sum(), 25),
        ("Varying coordinates without thresholding", cuts.loc[cuts.cut.eq(0), "varying"].eq(12).sum(), 25),
        ("Weakest retained factor in its strongest view (%)", f"{100 * best[best >= 0.01].min():.3f}", "1.684"),
    ])
    explained = by_cut(cuts, "seed", "ev_total")
    checks.append(("Pooled linear reconstruction (%) across cuts",
                   tuple(f"{100 * explained[c].mean():.2f}" for c in CUTS),
                   ("15.13", "15.13", "15.13", "15.13", "6.90", "4.64")))
    retained = cuts.loc[cuts.cut.eq(0.01)]
    for key in types.index:
        recall = by_cut(cuts, "seed", f"recall_{key}")
        checks.append((f"{key} recall unchanged at one decimal place with the 1% cut",
                       f"{100 * recall[0].mean():.1f}", f"{100 * recall[0.01].mean():.1f}"))
    for key, precision in (("DC", "54.7"), ("Platelet", "10.1")):
        tp, predicted = retained[f"tp_{key}"].sum(), retained[f"predicted_{key}"].sum()
        checks.append((f"Pooled {key} precision (%) at 1%", f"{100 * tp / predicted:.1f}", precision))
    for cell_type, expected in [("DC", ("72.7", "72.7", "61.6")), ("Platelet", ("67.3", "67.3", "28.6")),
                                ("NK", ("78.0", "78.0"))]:
        recall = by_cut(cuts, "seed", f"recall_{cell_type}")
        selected = [0, 0.01, 0.02][:len(expected)]
        thresholds = ", ".join(f"{100 * c:g}%" for c in selected)
        checks.append((f"{cell_type} recall (%) at {thresholds}",
                       tuple(f"{100 * recall[c].mean():.1f}" for c in selected), expected))
    return checks


def gbm():
    folder = STUDIES / "shared"
    counts = by_cut(read(folder, "gbm-cling-factor-counts.csv"), "seed", "retained", "threshold", CUTS[1:])
    assoc = read(folder, "gbm-retained-thresholds.csv").query("method == 'cling' and threshold >= 0.01")
    assoc = assoc.set_index("threshold", verify_integrity=True).sort_index()
    high = [0.01, 0.02, 0.05]
    if list(assoc.index) != high or not assoc.fits.eq(25).all():
        raise ValueError("Incomplete full-cohort GBM association results.")
    checks = [
        ("Full cohort: 25 fitted seeds", set(counts.index) == set(range(25)), True),
        ("Full cohort: all 30 factors retained in every fit at 0.25 and 0.5%", counts[list(LOW[:2])].eq(30).all().all(), True),
        ("Full cohort: mean counts at 1, 2 and 5%", tuple(f"{counts[c].mean():.1f}" for c in high), ("27.0", "17.9", "8.8")),
        ("Full cohort: counts agree with the separate association summary", counts[high].mean().equals(assoc.mean_retained), True),
        ("Full cohort: fits with a second methylation factor at 1, 2 and 5%", tuple(assoc.n_second_detected), (25, 25, 25)),
    ]
    for column, label, expected in [("mean_max_gcimp", "G-CIMP", "0.903"),
                                    ("mean_max_methylation", "methylation status", "0.911")]:
        values = assoc[column]
        checks.append((f"Full cohort: unchanged mean maximum adjusted R² for {label}",
                       (values.nunique() == 1, f"{values.iloc[0]:.3f}"), (True, expected)))

    folder = STUDIES / "gbm" / "validation" / "cutoff_sensitivity"
    ranks = read(folder, "threshold-ranks.csv").set_index("threshold", verify_integrity=True)
    performance = read(folder, "threshold-molecular.csv").query("method == 'cling'")
    axes = ranks.kept_1based.map(lambda s: tuple(map(int, s.split())))
    if tuple(ranks.sort_index().index) != CUTS or not (axes.map(lambda v: len(set(v))) == ranks.selected).all():
        raise ValueError("Inconsistent patient-level threshold ranks.")
    checks.append(("Patient-level fit: two factors excluded at 1%", ranks.at[0, "selected"] - ranks.at[0.01, "selected"], 2))
    one = performance.query("model == 'one' and outcome in ['G_CIMP_METHYLATION', 'SECONDARY_METHYLATION']")
    patients = ["outcome", "section"]
    r2 = by_cut(one, patients, "frozen_axis_test_adjusted_R2", "threshold")
    factor = by_cut(one, patients, "factor", "threshold")  # original one-based fitted axis, not its retained-column number
    if len(r2) != 4 or any(not factor[c].isin(axes[c]).all() for c in CUTS):
        raise ValueError("Missing test outcome or selected factor absent from retained loadings.")
    methyl = "SECONDARY_METHYLATION"
    maximum_change = (r2[0] - r2[0.01]).abs().max()
    checks.extend([
        ("Patient-level fit: same training-selected axis in both test platforms for each outcome and threshold",
         factor.groupby(level="outcome").nunique().eq(1).all().all(), True),
        (f"Patient-level fit: maximum test adjusted R² change, 1% versus all factors ({maximum_change:.7f} < 0.004)",
         maximum_change < 0.004, True),
        ("Patient-level fit: same training-selected factors at 1 and 2%", factor[0.01].equals(factor[0.02]), True),
        ("Patient-level fit: methylation factor selected at 1% excluded at 5%",
         all(k not in axes[0.05] for k in factor.loc[methyl, 0.01]), True),
    ])
    mgmt = by_cut(performance.query("model == 'all' and outcome == 'MGMT_STATUS'"), "section", "macro_F1", "threshold")
    for section, platform, expected_r2, expected_f1 in [
        ("test", "HM27", ("0.845", "0.511"), ("0.547", "0.571")),
        ("platform_test", "HM450", ("0.778", "0.513"), ("0.516", "0.558")),
    ]:
        checks.append((f"{platform}: methylation test adjusted R² at 1 and 5%",
                       tuple(f"{r2.loc[(methyl, section), c]:.3f}" for c in [0.01, 0.05]), expected_r2))
        checks.append((f"{platform}: MGMT macro-F1 at 1% and with all factors",
                       tuple(f"{mgmt.loc[section, c]:.3f}" for c in [0.01, 0]), expected_f1))
    return checks


def main():
    failed = 0
    for section, function in [("D.1 Simulations", simulations), ("D.2 PBMC", pbmc), ("D.3 GBM", gbm)]:
        print(section)
        for label, observed, expected in function():
            same = observed == expected
            failed += int(not same)
            print(f"  {'OK' if same else 'DIFF'}  {label}: {observed}" + ("" if same else f" (expected {expected})"))
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
