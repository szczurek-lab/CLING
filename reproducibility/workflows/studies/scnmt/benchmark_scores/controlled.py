"""Export scNMT-seq aggregate inputs and rebuild Tables 2, C.7 and C.8 summaries.

Use the outputs of the matched benchmark and its scoring step. No cell-level
data, embeddings, job IDs, hostnames or model objects are exported.
"""

import argparse
import hashlib
import json
import os
import runpy
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / "shared"
SCORES = runpy.run_path(str(HERE / "summarize.py"))
DIAG = runpy.run_path(str(HERE.parent / "fit_diagnostics" / "summarize.py"))
FIT_KEY = ["method", "seed"]
MAIN = "tables-1-and-2-seed-scores.csv"
SCIB = "single-cell-scores-by-seed.csv"
ARCHIVE_CHECK = "9e18153283045e3b8da93e4e9030f8bfd343380d6be3df7696575369da1c13d1"


def read_inputs(run):
    folder = run / "evaluation" / "tables"
    raw = (folder / "verification.json").read_bytes()
    check = json.loads(raw)
    if (check["case"] != "scnmt" or check["native_fits"] != 175 or check["verified_scores"] != 175
            or check["mask_disagreements"]):
        raise ValueError("Incomplete or inconsistent scNMT-seq evaluation")
    # The archived evaluation used scib-metrics 0.5.9 before it recorded that field.
    version = check["versions"].get("scib_metrics")
    if version is None and hashlib.sha256(raw).hexdigest() == ARCHIVE_CHECK:
        version = "0.5.9"
    if version != "0.5.9":
        raise ValueError("Expected scib-metrics 0.5.9")
    inputs = {}
    for stem in ("main_by_seed", "scib_by_seed", "per_seed", "loading_reference", "cohort_counts",
                 "prediction_folds", "scnmt_all_factors", "loading_matches"):
        path = folder / f"{stem}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != check["tables"][path.name]:
            raise ValueError(f"{path.name} differs from the verified evaluation")
        inputs[stem] = pd.read_csv(path, float_precision="round_trip")
    return inputs


def resources(manifest, evaluated):
    """Match the evaluated fits to the measured runs before dropping private fields."""
    m = manifest.sort_values(["seed", "position"])
    spec = ["node", "job", "cores", "socket", "cpu"]
    if (m[spec].isna().any().any() or not m.groupby("seed")[spec].nunique().eq(1).all().all()
            or m.cpu.nunique() != 1 or m.job.nunique() != 25 or not m.max_threads.between(0, 4).all()
            or not m.cores.str.split(".").str.len().eq(4).all()):
        raise ValueError("Hardware or thread allocation differs within the controlled benchmark")
    if (not m.ok.eq(True).all() or not m.exit.eq(0).all() or not m.N.eq(1518).all()
            or not m.end_unix.gt(m.start_unix).all()
            or m.groupby("seed").end_unix.shift().gt(m.start_unix).any()):
        raise ValueError("Failed, overlapping or incomplete fits")
    same = ["K", "fit_seconds", "peak_mib", "node", "embedding_sha"]
    lhs = m.set_index(FIT_KEY, verify_integrity=True).sort_index()
    rhs = evaluated.set_index(FIT_KEY, verify_integrity=True).sort_index()
    if not lhs[same].equals(rhs[same]):
        raise ValueError("Evaluated fits do not match measured runs")
    rows = rhs[["K", "max_abs_r", "fit_seconds", "peak_mib", "final_elbo"]].join(lhs[["position", "sweeps"]])
    rows["block"] = pd.factorize(lhs.node)[0]  # Opaque node IDs, one per seed in the paper.
    cling = lhs.loc["cling"]
    if (not cling.reason.isin(["three_blocks", "early_exit", "qualified_at_cap"]).all()
            or not cling.sweeps.between(4000, 48000).all() or not cling.sweeps.mod(2000).eq(0).all()):
        raise ValueError("One or more CLING fits did not reach the stopping criterion")
    rows["reason"] = lhs.reason.where(lhs.index.get_level_values("method") == "cling")
    return rows.reset_index().sort_values(["seed", "position"])


def check_averages(inputs, fits):
    """Verify reductions from private evaluation details before dropping them."""
    main = inputs["main_by_seed"]
    key = FIT_KEY + ["outcome"]

    def compare(observed, expected, what):
        x, y = observed.sort_index(), expected.sort_index()
        if not x.index.equals(y.index) or not np.allclose(x, y, rtol=0, atol=1e-12):
            raise ValueError(f"Inconsistent {what}")

    axes = inputs["scnmt_all_factors"].rename(columns={"task": "outcome"})
    widths = axes.merge(fits[FIT_KEY + ["K"]], on=FIT_KEY, how="left", validate="many_to_one")
    if (axes.duplicated(key + ["factor"]).any() or not np.isfinite(axes.adj_r2).all()
            or not widths.groupby(key).factor.transform("size").eq(widths.K).all()):
        raise ValueError("Missing or repeated factor associations")
    compare(axes.groupby(key).adj_r2.max(), main[main.block == "recovery"].set_index(key).score,
            "maximum adjusted R-squared")

    folds = inputs["prediction_folds"]
    if (folds.duplicated(key + ["fold"]).any() or not folds.groupby(key).size().eq(5).all()
            or not folds.score.between(0, 1).all() or folds.test_rows_sha.isna().any()
            or not folds.groupby(["seed", "outcome", "fold"]).test_rows_sha.nunique().eq(1).all()):
        raise ValueError("Invalid or unmatched prediction folds")
    compare(folds.groupby(key).score.mean(), main[main.block == "prediction"].set_index(key).score,
            "mean fold macro-F1")

    matches = inputs["loading_matches"]
    terms = ["method", "reference_seed", "other_seed"]
    reference = inputs["loading_reference"].set_index(terms, verify_integrity=True)
    if (any(matches.duplicated(terms + [column]).any() for column in ("reference_factor", "other_factor"))
            or not matches.abs_cosine.between(0, 1 + 1e-12).all()):
        raise ValueError("Invalid or repeated loading matches")
    compare(matches.groupby(terms).size(), reference.n_matches, "number of matched factors")
    compare(matches.groupby(terms).abs_cosine.mean(), reference.loading_stability, "mean loading cosine")


def write_scores(inputs, fits, shared):
    main = inputs["main_by_seed"][["table", "block", "outcome", "method", "seed", "score"]].copy()
    comp = inputs["scib_by_seed"]
    if not main.table.eq(2).all() or not comp.table.eq(2).all() or not comp.block.eq("component").all():
        raise ValueError("Unexpected table or component rows")
    main["method"] = main.method.replace({"mojitoo-official": "mojitoo"})
    # Preserve Table 1 and unrelated datasets verbatim, including numeric precision.
    prior = pd.read_csv(SHARED / MAIN, dtype=str, keep_default_na=False)
    other = prior[prior.table != "2"]
    result = main if other.empty else pd.concat([other, main], ignore_index=True)
    result.to_csv(shared / MAIN, index=False)
    comp = comp.merge(fits[FIT_KEY + ["K"]], on=FIT_KEY, how="left", validate="many_to_one")
    if comp.K.isna().any():
        raise ValueError("Missing scored embedding dimensions")
    comp = comp.rename(columns={"seed": "fit_seed", "K": "width", "outcome": "metric"})
    comp = comp.assign(dataset="scnmt", cells=1518, batches=24, scib_metrics="0.5.9")
    prior = pd.read_csv(SHARED / SCIB, dtype=str, keep_default_na=False)
    other = prior[prior.dataset != "scnmt"]
    result = comp[prior.columns] if other.empty else pd.concat([other, comp[prior.columns]], ignore_index=True)
    result.to_csv(shared / SCIB, index=False)


def export(run, output):
    inputs = read_inputs(run)
    manifest = pd.read_csv(run / "manifest.csv", float_precision="round_trip")
    fits = resources(manifest, inputs["per_seed"])
    check_averages(inputs, fits)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shared = root / "shared"
        scores = root / "scnmt" / "benchmark_scores"
        diag = root / "scnmt" / "fit_diagnostics"
        for folder in (shared, scores, diag):
            folder.mkdir(parents=True)
        write_scores(inputs, fits, shared)
        SCORES["main"](scores, shared)
        SCORES["cohort_counts"](inputs["cohort_counts"]).to_csv(scores / "cohort-counts.csv", index=False)
        fits.to_csv(diag / "resources-by-seed.csv", index=False)
        columns = ["method", "reference_seed", "other_seed", "n_matches", "loading_stability"]
        inputs["loading_reference"][columns].to_csv(diag / "loading-reference.csv", index=False)
        DIAG["diagnostics"](diag).to_csv(diag / "diagnostics-summary.csv", index=False)
        for path in root.rglob("*.csv"):
            target = output / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    print(f"Controlled summaries written to {output}")
    print("Median paired fit-time ratios relative to CLING", DIAG["paired_ratios"](output / "scnmt" / "fit_diagnostics"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Defaults to SCNMT_RUN or CLING_WORK/scnmt_native")
    parser.add_argument("--output", type=Path, help="Defaults to <run>/publication/studies")
    args = parser.parse_args()
    run = args.run or os.environ.get("SCNMT_RUN")
    if not run:
        if not os.environ.get("CLING_WORK"):
            parser.error("Provide --run or set SCNMT_RUN or CLING_WORK")
        run = Path(os.environ["CLING_WORK"]) / "scnmt_native"
    run = Path(run)
    export(run, args.output or run / "publication" / "studies")
