"""Export the Evo-Devo results used by Tables 1, C.4, C.5 and C.6."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from studies.evo_devo.controlled.paths import METHODS, REPORTED, SEEDS, VIEWS, require, run_dir, sha  # noqa: E402
from studies.evo_devo.fit_diagnostics import collect, summarize  # noqa: E402

SHARED = HERE.parents[1] / "shared"
MAIN = "tables-1-and-2-seed-scores.csv"
KEY = ["method", "seed"]
SPECIES = {"Human": 23, "Mouse": 14, "Opossum": 15, "Rabbit": 15, "Rat": 16}


def read_inputs(root):
    folder = root / "evaluation" / "tables"
    info = json.loads((folder / "verification.json").read_text())
    size = len(METHODS) * len(SEEDS)
    require(info["case"] == "evo" and info["native_fits"] == info["verified_scores"] == size
            and not info["mask_disagreements"] and info["methods"] == list(METHODS)
            and info["seeds"] == list(SEEDS), "Incomplete or inconsistent Evo-Devo verification")
    result = {}
    for stem in ("main_by_seed", "prediction_folds", "per_seed", "C7_concentration_by_seed",
                 "C6_by_seed", "C6_representative", "cohort_counts"):
        path = folder / f"{stem}.csv"
        require(sha(path) == info["tables"][path.name], f"Unverified {path.name}")
        result[stem] = pd.read_csv(path, float_precision="round_trip")
    return result


def compare(x, y, label):
    x, y = x.sort_index(), y.sort_index()
    require(x.index.equals(y.index) and np.allclose(x, y, atol=1e-12, rtol=0), f"Inconsistent {label}")


def check_scores(inputs):
    fits = inputs["per_seed"].set_index(KEY, verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product([METHODS, SEEDS], names=KEY)
    require(fits.index.equals(expected.sort_values()), "Missing fit or seed")
    linear = fits.loc[["cling", "mofa", "muvi", "pca"]]
    require(linear.mask_recomputed.eq(True).all() and linear.K.eq(linear.raw_count).all(),
            "Invalid retention masks")
    views = fits[["r2_" + v for v in VIEWS]]
    require(np.isfinite(views).all().all(), "Missing organ scores")
    compare(views.mean(axis=1), fits.full_r2, "mean organ reconstruction")
    for method in METHODS:
        if method.startswith("multigrate-"):
            require(fits.loc[method].K.eq(int(method.split("-")[1])).all(), "Incomplete embedding")
    require(round(fits.loc["cling"].K.mean()) == 25, "Incorrect matched Multigrate dimension")

    main = inputs["main_by_seed"]
    key = KEY + ["outcome"]
    scores = main.set_index(key, verify_integrity=True).score.sort_index()
    outcomes = pd.MultiIndex.from_product([METHODS, SEEDS, ["age", "species"]], names=key)
    require(main.table.eq(1).all() and main.block.eq("prediction").all()
            and scores.index.equals(outcomes.sort_values()), "Expected both Table 1 outcomes")
    folds = inputs["prediction_folds"]
    require(folds.n.eq(83).all() and np.isfinite(folds.score).all() and folds.score.le(1).all()
            and folds[folds.outcome == "species"].score.ge(0).all()
            and folds[folds.outcome == "species"].classes.eq(5).all()
            and not folds.duplicated(key + ["fold"]).any() and folds.fold.isin(range(1, 6)).all()
            and folds.groupby(key).size().eq(5).all() and not folds.test_rows_sha.isna().any()
            and folds.groupby(["seed", "outcome", "fold"]).test_rows_sha.nunique().eq(1).all(),
            "Incorrect or unmatched prediction folds")
    compare(folds.groupby(key).score.mean(), scores, "mean fold scores")

    signal = inputs["C7_concentration_by_seed"].set_index(KEY, verify_integrity=True)
    compare(signal.stage_rho, fits.stage_rho, "maximum absolute stage correlation")
    compare(signal.species_eta2, fits.species_eta2, "maximum species association")
    by_seed = inputs["C6_by_seed"].set_index(KEY, verify_integrity=True)
    compare(by_seed.factor, signal.stage_factor, "stage coordinates")
    selected = inputs["C6_representative"].set_index("method", verify_integrity=True)
    require(set(selected.index) == set(METHODS), "Incomplete Table C.6")
    for method in METHODS:
        block = fits.loc[method]
        delta = (block.stage_rho - block.stage_rho.median()).abs()
        seed = block.final_elbo.idxmax() if method == "cling" else delta.idxmin()
        row = selected.loc[method]
        require(row.seed == seed and row.factor == signal.at[(method, seed), "stage_factor"]
                and by_seed.loc[method].representative.sum() == 1
                and by_seed.at[(method, seed), "representative"]
                and signal.loc[method].representative.sum() == 1 and signal.at[(method, seed), "representative"],
                "Wrong representative seed or factor")
        for species in SPECIES:
            require(-1 <= row[species] <= 1 and row[species] == by_seed.at[(method, seed), species],
                    "Wrong within-species correlation")
    counts = inputs["cohort_counts"].set_index("label", verify_integrity=True)
    require(counts.n.to_dict() == SPECIES and counts.min_age.eq(1).all()
            and counts.max_age.eq(counts.n).all(), "Invalid species counts or stage range")


def export(root, output):
    inputs = read_inputs(root)
    check_scores(inputs)
    manifest = pd.read_csv(root / "manifest.csv", float_precision="round_trip")
    fits = collect.resources(manifest, inputs["per_seed"])
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        tables = stage / "evo_devo" / "benchmark_scores"
        diag = stage / "evo_devo" / "fit_diagnostics"
        shared = stage / "shared"
        for folder in (tables, diag, shared):
            folder.mkdir(parents=True)
        # Restrict exported fields to aggregate data. Leave allocation IDs and native scores private.
        columns = ["task", "label", "n", "pct", "prediction_included", "min_age", "max_age"]
        inputs["cohort_counts"][columns].to_csv(tables / "cohort-counts.csv", index=False)
        reps = inputs["C6_representative"]
        columns = ["method", "seed", "factor", *SPECIES, "representative", "rule"]
        reps.loc[reps.method.isin(REPORTED), columns].to_csv(tables / "within-species.csv", index=False)
        fits.to_csv(diag / "fit-diagnostics-by-seed.csv", index=False)
        summarize.diagnostics(diag).to_csv(diag / "fit-diagnostics-summary.csv", index=False)
        main = inputs["main_by_seed"]
        columns = ["table", "block", "outcome", "method", "seed", "score"]
        new = main.loc[main.method.isin(REPORTED), columns].copy()
        new["method"] = new.method.replace({"mojitoo-official": "mojitoo"})
        prior = pd.read_csv(SHARED / MAIN, dtype=str, keep_default_na=False)
        result = pd.concat([new, prior[prior.table != "1"]], ignore_index=True)
        result.to_csv(shared / MAIN, index=False)
        for path in stage.rglob("*.csv"):
            target = output / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    print(f"Controlled summaries written to {output}")
    print("Median paired fit-time ratios relative to CLING",
          summarize.paired_ratios(output / "evo_devo" / "fit_diagnostics"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Defaults to EVO_RUN or CLING_WORK/evo_native")
    parser.add_argument("--output", type=Path, help="Defaults to <run>/publication/studies")
    args = parser.parse_args()
    base = args.run or run_dir()
    export(base, args.output or base / "publication" / "studies")
