"""Summarise the scNMT-seq scores behind Table 2 and Appendix Tables C.7 and C.8B.

Reads the per-seed scores of all methods (../../shared/tables-1-and-2-seed-scores.csv and the scNMT-seq rows of
../../shared/single-cell-scores-by-seed.csv), writes scores-by-seed.csv, endpoint-summary.csv,
table2-paired-tests.csv and table2-presentation.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, wilcoxon

ARMS = ["cling", "mofa", "pca", "muvi", "mojitoo", "multigrate-16", "multigrate-10"]
TASKS = ["celltype_fine", "celltype_coarse", "stage"]
BIO = ["ari", "nmi", "asw_label", "clisi", "isolated_label_asw"]
BATCH = ["asw_batch", "ilisi", "kbet_per_label", "graph_connectivity", "pcr_comparison"]
COMPONENTS = BIO + BATCH
KEY = ["block", "outcome", "method", "seed"]


def cohort_counts(raw):
    labels = raw[["task", "label", "n", "prediction_included", "embryos"]].copy()
    sizes = labels.groupby("task").size().to_dict()
    if (sizes != {"stage": 2, "celltype_fine": 20, "celltype_coarse": 5}
            or labels.duplicated(["task", "label"]).any() or labels.label.isna().any()
            or not labels.n.gt(0).all() or not labels.n.mod(1).eq(0).all()
            or not labels.groupby("task").n.sum().eq(1518).all()
            or not labels.prediction_included.eq(labels.n.ge(5)).all()
            or labels.loc[labels.task == "stage", "embryos"].sum() != 24):
        raise ValueError("Inconsistent scNMT-seq cohort counts")
    return labels


def cohort_rows(path):
    counts = cohort_counts(pd.read_csv(path))
    aliases = {"Def._endoderm": "Definitive endoderm", "ExE_mesoderm": "Extra-embryonic mesoderm",
               "Haematoendothelial_progenitors": "Haemato-endothelial progenitors"}
    # C.7 displays visceral endoderm before paraxial mesoderm at n=26.
    # Otherwise ties follow alphabetical order (caudal before haemato-endothelial at n=5).
    rows = []
    for task, title in [("stage", "Stage"), ("celltype_fine", "Cell type (fine-grained)"),
                        ("celltype_coarse", "Cell type (coarse-grained)")]:
        subset = counts[counts.task == task]
        total = int(subset.n.sum())
        ordered = sorted(subset.itertuples(), key=lambda x: (-x.n, x.label != "Visceral_endoderm", x.label))
        classes = []
        for record in ordered:
            name = aliases.get(record.label, record.label.replace("_", " ").capitalize())
            classes.append(f"{name} ({100 * record.n / total:.2f})")
        rows.append([title, ", ".join(classes), str(total)])
    return rows


def validate(df):
    endpoints = {"recovery": TASKS, "prediction": TASKS, "integration": ["bio", "batch", "overall"],
                 "component": COMPONENTS}
    expected = {(b, o, m, s) for b, outcomes in endpoints.items() for o in outcomes for m in ARMS for s in range(25)}
    if (len(df) != len(expected) or set(df[KEY].itertuples(index=False, name=None)) != expected
            or not np.isfinite(df.score).all()):
        raise ValueError("Expected 19 scores for each of 7 methods and 25 seeds")
    wide = df[df.block.isin(["integration", "component"])].pivot(
        index=["method", "seed"], columns="outcome", values="score")
    bio, batch = wide[BIO].mean(axis=1), wide[BATCH].mean(axis=1)
    for name, result in [("bio", bio), ("batch", batch), ("overall", 0.6 * bio + 0.4 * batch)]:
        if not np.allclose(wide[name], result, rtol=0, atol=1e-12):
            raise ValueError(f"Composite {name} disagrees with individual scIB scores")


def tests(scores, methods):
    """Two-sided Wilcoxon signed-rank tests of the best method against each other method,
    with Benjamini-Hochberg correction within each block."""
    rows = []
    for block, group in scores.groupby("block", sort=False):
        rows_in_block = []
        for outcome, data in group.groupby("outcome", sort=False):
            wide = data.pivot(index="seed", columns="method", values="score")[methods]
            means = wide.mean()
            best = means.idxmax()
            for method in methods:
                if method == best:
                    continue
                diff = (wide[best] - wide[method]).to_numpy()
                p = 1.0 if not np.any(diff) else wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue
                rows_in_block.append(dict(block=block, outcome=outcome, winner=best, other=method, n=25,
                                          winner_mean=means[best], other_mean=means[method], p=p))
        q = false_discovery_control([r["p"] for r in rows_in_block], method="bh")
        for row, value in zip(rows_in_block, q):
            row.update(q=value, in_bold_set=value >= 0.05, bh_family_size=len(rows_in_block))
        rows.extend(rows_in_block)
    return pd.DataFrame(rows)


def method_scores(shared):
    primary = pd.read_csv(shared / "tables-1-and-2-seed-scores.csv", float_precision="round_trip").query("table==2")[KEY + ["score"]]
    components = (pd.read_csv(shared / "single-cell-scores-by-seed.csv", float_precision="round_trip")
                  .query('dataset=="scnmt"')
                  .rename(columns={"metric": "outcome", "fit_seed": "seed"}).assign(block="component")
                  .replace({"method": {"mojitoo-official": "mojitoo", "multigrate-matched": "multigrate-10"}})[KEY + ["score"]])
    return pd.concat([primary, components], ignore_index=True)


def main(root, shared):
    scores = method_scores(shared)
    validate(scores)
    scores = scores.sort_values(KEY)
    scores.to_csv(root / "scores-by-seed.csv", index=False)
    paired = tests(scores.query('block!="component"'), ARMS)
    if len(paired) != 54 or set(paired.bh_family_size) != {18} or not np.isfinite(paired.q).all():
        raise ValueError("Expected three blocks of 18 paired comparisons")
    paired.to_csv(root / "table2-paired-tests.csv", index=False)
    summary = scores.groupby(KEY[:-1], as_index=False).agg(mean=("score", "mean"), sd=("score", "std"), runs=("score", "count"))
    summary.to_csv(root / "endpoint-summary.csv", index=False)
    table = summary.query('block!="component"').copy()
    table["winner"] = ""
    table["bold"] = False
    table["next_outside_q"] = np.nan
    table["stars"] = ""
    for (block, outcome), g in paired.groupby(["block", "outcome"]):
        winner = g.winner.iloc[0]
        top = {winner, *g.loc[g.q >= 0.05, "other"]}
        outside = g[g.q < 0.05].sort_values("other_mean", ascending=False)
        q = float(outside.q.iloc[0]) if len(outside) else 1.0
        ix = (table.block == block) & (table.outcome == outcome)
        table.loc[ix, "winner"] = winner
        table.loc[ix, "bold"] = table.loc[ix, "method"].isin(top)
        table.loc[ix, "next_outside_q"] = q
        table.loc[ix, "stars"] = ""
        table.loc[ix & (table.method == winner), "stars"] = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
    table.to_csv(root / "table2-presentation.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--shared", type=Path, default=Path(__file__).resolve().parents[2] / "shared")
    a = p.parse_args()
    main(a.root, a.shared)
