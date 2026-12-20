"""Export Evo-Devo Figures C.7–C.10 from a fresh controlled evaluation.

python factor_concentration.py --evaluation "$EVO_RUN/evaluation" --output-dir DEST

Run benchmark_scores/evaluate.py first. Only the plotted stage coordinate for
each species and stage is exported from the private trajectory file. To rebuild
the figures from the supplied aggregate tables, use plot_from_tables.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr

METHODS = {
    "cling": ("CLING", "#d62728"),
    "mofa": ("MOFA", "#1f77b4"),
    "muvi": ("MuVI", "#9467bd"),
    "pca": ("PCA", "#bcbd22"),
    "mojitoo-official": ("MOJITOO", "#008578"),
    "multigrate-16": ("Multigrate (K=16)", "#cd7729"),
    "multigrate-25": ("Multigrate (K=25)", "#8c564b"),
}
SPECIES = {"Human": 23, "Mouse": 14, "Opossum": 15, "Rabbit": 15, "Rat": 16}
ORGANS = ["brain", "cerebellum", "heart", "liver", "testis"]
FILES = ["concentration-by-seed.csv", "representative-trajectories.csv", "factor-associations.csv"]


def read_table(path, columns=None):
    data = pd.read_csv(path, usecols=columns, float_precision="round_trip")
    if columns is not None:
        data = data[columns]
    if "method" in data:
        data = data[data.method.isin(METHODS)]
    return data


def figure_tables(evaluation):
    source = evaluation / "tables"
    digests = json.loads((source / "verification.json").read_text())["tables"]
    for filename in ("C7_concentration_by_seed.csv", "per_seed.csv", "C9_C10_representative.csv", "C6_representative.csv"):
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != digests[filename]:
            raise ValueError(f"{filename} differs from the verified evaluation")
    scores = read_table(source / "C7_concentration_by_seed.csv", [
        "method", "seed", "stage_factor", "stage_rho", "stage_sign", "species_factor",
        "species_eta2", "representative", "rule",
    ])
    fits = read_table(source / "per_seed.csv", ["method", "seed", "K", "final_elbo"])
    scores = scores.merge(fits, on=["method", "seed"], how="left", validate="one_to_one")
    curves = read_table(evaluation / "private" / "C8_trajectories.csv", [
        "method", "seed", "factor", "species", "stage_index", "oriented_score",
    ])
    factors = read_table(source / "C9_C10_representative.csv", [
        "seed", "factor", "original_factor", "age_rho", "age_p", "age_q", "species_eta2",
        "species_p", "species_q", *ORGANS, "total", "top_organ", "specificity", "plot_order",
    ]).sort_values("plot_order")
    reference = read_table(source / "C6_representative.csv").set_index("method", verify_integrity=True)
    validate(scores, curves, factors, reference)
    return scores, curves, factors


def validate(scores, curves, factors, reference=None):
    """Check representative choices, trajectory orientation and the shared factor order."""
    for method in METHODS:
        rows = scores[scores.method == method].sort_values("seed").set_index("seed")
        if list(rows.index) != list(range(25)) or rows.representative.sum() != 1:
            raise ValueError(f"{method} requires 25 seeds and one representative")
        if not rows.stage_rho.between(0, 1).all() or not rows.species_eta2.between(0, 1).all():
            raise ValueError(f"Invalid coordinate associations for {method}")
        if not (rows.stage_factor.between(1, rows.K) & rows.species_factor.between(1, rows.K)).all():
            raise ValueError(f"Selected coordinate outside the native embedding for {method}")
        if method == "cling":
            if not np.isfinite(rows.final_elbo).all() or round(rows.K.mean()) != 25:
                raise ValueError("Check CLING ELBO values and the matched Multigrate width")
            seed = rows.final_elbo.idxmax()
            rule = "max_elbo"
        else:
            # Seeds are sorted so idxmin resolves ties to the lowest seed.
            seed = (rows.stage_rho - rows.stage_rho.median()).abs().idxmin()
            rule = "median_global_abs_rho"
        if not rows.loc[seed, "representative"] or not rows.rule.eq(rule).all():
            raise ValueError(f"Wrong representative fit for {method}")
        curve = curves[curves.method == method]
        if (len(curve) != sum(SPECIES.values()) or not curve.seed.eq(seed).all()
                or not curve.factor.eq(rows.loc[seed, "stage_factor"]).all()
                or not np.isfinite(curve.oriented_score).all()):
            raise ValueError(f"Inconsistent trajectory for {method}")
        pooled = spearmanr(curve.stage_index, curve.oriented_score).statistic
        np.testing.assert_allclose(pooled, rows.loc[seed, "stage_rho"], rtol=0, atol=1e-10)
        for species, size in SPECIES.items():
            group = curve[curve.species == species]
            if sorted(group.stage_index) != list(range(1, size + 1)):
                raise ValueError(f"Unexpected stages for {method} in {species}")
            if reference is not None:
                rho = spearmanr(group.stage_index, group.oriented_score).statistic
                np.testing.assert_allclose(rho, reference.loc[method, species], rtol=0, atol=1e-10)
        if reference is not None:
            if reference.loc[method, "seed"] != seed or reference.loc[method, "factor"] != rows.loc[seed, "stage_factor"]:
                raise ValueError(f"Table C.6 and Figure C.8 disagree for {method}")

    cling = scores[(scores.method == "cling") & scores.representative].iloc[0]
    expected = list(range(1, int(cling.K) + 1))
    if (not factors.seed.eq(cling.seed).all() or sorted(factors.factor) != expected
            or factors.plot_order.tolist() != expected or not factors.total.is_monotonic_decreasing):
        raise ValueError("Heatmaps require all retained CLING factors in descending order of summed R²")
    by_factor = factors.set_index("factor")
    np.testing.assert_allclose(by_factor.at[cling.stage_factor, "age_rho"], cling.stage_rho * cling.stage_sign,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(by_factor.at[cling.species_factor, "species_eta2"], cling.species_eta2,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(factors.age_rho.abs().max(), cling.stage_rho, rtol=0, atol=1e-12)
    np.testing.assert_allclose(factors.species_eta2.max(), cling.species_eta2, rtol=0, atol=1e-12)
    # One family spanning both covariates and every retained factor.
    q = false_discovery_control(np.r_[factors.age_p, factors.species_p], method="bh")
    np.testing.assert_allclose(q, np.r_[factors.age_q, factors.species_q], rtol=1e-10, atol=0)
    organ_r2 = factors[ORGANS]
    if (not np.isfinite(organ_r2).all().all() or (organ_r2 < 0).any().any()
            or (organ_r2 > 1).any().any() or not organ_r2.idxmax(axis=1).eq(factors.top_organ).all()):
        raise ValueError("Invalid organ-wise variance estimates")
    np.testing.assert_allclose(organ_r2.sum(axis=1), factors.total, rtol=1e-12)
    np.testing.assert_allclose(organ_r2.max(axis=1) / factors.total, factors.specificity, rtol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    tables = figure_tables(args.evaluation)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in zip(FILES, tables):
        data.to_csv(args.output_dir / name, index=False)
    from plot_from_tables import draw

    draw(args.output_dir, *tables)


if __name__ == "__main__":
    main()
