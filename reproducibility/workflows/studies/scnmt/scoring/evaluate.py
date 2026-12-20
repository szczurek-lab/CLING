"""Score matched scNMT-seq embeddings and collect Tables 2, C.7 and C.8 inputs."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linear_sum_assignment

SCRIPT = Path(__file__).resolve()
WF = SCRIPT.parents[3]
sys.path.insert(0, str(WF))
from studies.scnmt.controlled.paths import METHODS, VIEWS, N, SEEDS, sha  # noqa: E402

SCORER = WF / "analysis/single_cell.py"
LINEAR = ("cling", "mofa", "muvi", "pca")
BIO = ("ari", "nmi", "asw_label", "clisi", "isolated_label_asw")
BATCH = ("asw_batch", "ilisi", "kbet_per_label", "graph_connectivity", "pcr_comparison")
# Required observations and classes for prediction. Association uses all cells.
TASKS = {"celltype_fine": (1513, 18), "celltype_coarse": (1518, 5), "stage": (1518, 2)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def paths(parser):
    work = os.getenv("CLING_WORK")
    run = os.getenv("SCNMT_RUN") or (Path(work) / "scnmt_native" if work else None)
    data = os.getenv("SCNMT_DATA") or WF / "benchmarks/real_scnmt/data/processed"
    parser.add_argument("--run", type=Path, default=run, required=run is None)
    parser.add_argument("--data", type=Path, default=data)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def publish(path, payload):
    """Allow identical replays. A different run needs its own output folder."""
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(payload)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            check(path.read_bytes() == payload, f"Refusing to overwrite {path.name}")


def dump(path, values):
    text = json.dumps(values, allow_nan=False, sort_keys=True, indent=2, default=lambda v: v.item())
    publish(path, (text + "\n").encode())


def readcsv(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def manifest(root, seed=None):
    """Check all allocations. Open only the native fits needed by this task."""
    rows = {}
    blocks = {}
    for entry in readcsv(root / "manifest.csv"):
        key = method, s = entry["method"], int(entry["seed"])
        check(key not in rows and method in METHODS and s in SEEDS, "Unexpected or duplicate fit")
        allocation = tuple(entry[field] for field in ("job", "node", "socket", "cores"))
        check(blocks.setdefault(s, allocation) == allocation, "Unpaired timing block")
        check(int(entry["N"]) == N and int(entry["exit"]) == 0, "Invalid fit status or size")
        path = root / "private" / str(s) / (method + ".npz")
        check((root / entry["embedding"]).resolve() == path.resolve(), "Unexpected embedding path")
        for field in ("fit_seconds", "peak_mib"):
            entry[field] = float(entry[field])
            check(np.isfinite(entry[field]) and entry[field] > 0, "Invalid resource measurement")
        rows[key] = dict(entry, seed=s, path=path)
    check(set(rows) == set(itertools.product(METHODS, SEEDS)), "Missing method or seed")
    check(len({x[0] for x in blocks.values()}) == len(SEEDS), "Expected distinct allocations")
    return {k: v for k, v in rows.items() if seed is None or k[1] == seed}


def indexed(path):
    frame = pd.read_csv(path, sep="\t", index_col=0)
    check(not frame.index.hasnans, "Missing cell identifiers")
    frame.index = frame.index.astype(str)
    check(frame.index.is_unique, "Duplicate cell identifiers")
    return frame


def cohort(proc):
    files = {k: proc / f"view_{k}.tsv" for k in VIEWS}
    check(set(files.values()) == set(proc.glob("view_*.tsv")), "Unexpected set of input views")
    hashes = {k: sha(v) for k, v in files.items()}
    hashes["covariates"] = sha(proc / "covariates.tsv")
    cov = indexed(proc / "covariates.tsv")
    matrices = {}
    for name, path in files.items():
        frame = indexed(path)
        if not matrices:
            cells = frame.index
        check(set(cells) == set(frame.index) == set(cov.index), "Inconsistent cell coverage")
        x = frame.reindex(cells).to_numpy(dtype=float)
        check(x.shape == (N, 500) and not np.isinf(x).any() and np.isfinite(x).any(0).all(),
              "Wrong input shape or values")
        matrices[name] = x
    cov = cov.reindex(cells)
    check(not cov[[*TASKS, "embryo"]].isna().any().any(), "Missing labels")
    check([cov[t].nunique() for t in TASKS] == [20, 5, 2], "Unexpected class counts")
    check(cov.embryo.nunique() == 24 and cov.groupby("embryo").stage.nunique().max() == 1,
          "Unexpected batch labels")
    check(sorted(cov.groupby("stage").embryo.nunique()) == [9, 15]
          and sorted(cov.stage.value_counts()) == [550, 968], "Unexpected stage sizes")
    return SimpleNamespace(proc=proc, ids=cells.to_numpy(dtype=str), cov=cov, X=matrices, hashes=hashes)


def verified_cohort(root, proc, seeds):
    data = cohort(proc)
    expected = {f"view_{k}.tsv": data.hashes[k] for k in VIEWS}
    expected["covariates.tsv"] = data.hashes["covariates"]
    for s in seeds:
        record = json.loads((root / "runs" / str(s) / "finished.json").read_text())
        check(all(record["fingerprints"].get(k) == v for k, v in expected.items()),
              "Scoring inputs differ from the measured fit inputs")
    return data


def fit_data(row, data):
    """Validate the native matrix in its original dtype before aligning to the input cells."""
    name = row["method"]
    check(sha(row["path"]) == row["embedding_sha"], "Embedding digest mismatch")
    with np.load(row["path"], allow_pickle=False) as f:
        ids = pd.Index(f["samples"].astype(str))
        check(ids.is_unique and set(ids) == set(data.ids), "Cell coverage mismatch")
        ix = ids.get_indexer(data.ids)
        raw = f["Z"]
        check(raw.shape == (len(ix), int(row["K"])) and digest(raw) == row["z_digest"],
              "Wrong native width or contents")
        z = np.asarray(raw, dtype=float)[ix]
        check(1 <= z.shape[1] <= 30 and np.isfinite(z).all() and (np.std(z, axis=0) > 0).all(),
              "Invalid embedding coordinates")
        if name.startswith("multigrate-"):
            check(z.shape[1] == int(name.split("-")[-1]), "Incomplete Multigrate embedding")
        elbo = float(f["final_elbo"].item()) if name in LINEAR and "final_elbo" in f else None
        check(elbo is None or np.isfinite(elbo), "Nonfinite final ELBO")
        check(name != "cling" or elbo is not None, "Missing CLING ELBO")
        fit = SimpleNamespace(z=z, elbo=elbo, reordered=not np.array_equal(ix, np.arange(len(z))))
        if name in LINEAR:
            fit.full = np.asarray(f["Z_full"], dtype=float)[ix]
            fit.keep = f["kept"]
            check(fit.full.shape == (len(ix), 30) and np.isfinite(fit.full).all()
                  and np.issubdtype(fit.keep.dtype, np.integer) and fit.keep.ndim == 1
                  and np.array_equal(fit.keep, np.unique(fit.keep)) and fit.keep.size == z.shape[1]
                  and fit.keep.min() >= 0 and fit.keep.max() < 30
                  and np.array_equal(fit.full[:, fit.keep], z), "Invalid retained columns")
            fit.W = {k: np.asarray(f["W_full_" + k], dtype=float) for k in data.X}
            check(all(w.shape == (500, 30) and np.isfinite(w).all() for w in fit.W.values()),
                  "Invalid loading matrix")
            fit.r2 = np.asarray(f["r2"], dtype=float)
            check(fit.r2.shape == (30, len(data.X)) and np.isfinite(fit.r2).all(), "Invalid R²")
            fit.saved_views = {k: f[k] for k in ("var_expl_per_view_full", "adapter_var_view") if k in f}
    return fit


def variance(method, fit, data):
    """Reconstruct each linear method on the same observed or imputed inputs it used."""
    if method not in LINEAR:
        return {}
    by_view, by_factor = {}, []
    z = fit.full
    for name, x in data.X.items():
        if method in ("pca", "muvi"):
            x = np.where(np.isnan(x), np.nanmedian(x, axis=0), x)
        x = x - np.nanmean(x, axis=0)
        obs = np.isfinite(x)
        x = np.where(obs, x, 0.0)
        total = np.square(x).sum()
        check(total > 0, "Zero input norm")
        w = fit.W[name]
        # Single-coordinate reduction in SSE = 2<X,zw'> - ||mask * zw'||².
        gain = 2.0 * np.sum((z.T @ x) * w.T, axis=1)
        if obs.all():
            gain -= np.sum(z * z, axis=0) * np.sum(w * w, axis=0)
        else:
            gain -= np.sum(((z * z).T @ obs.astype(float)) * (w * w).T, axis=1)
        by_factor.append(gain / total)
        by_view[name] = 1.0 - float(np.square((x - z @ w.T) * obs).sum()) / total
    r2 = np.column_stack(by_factor)
    if method == "cling":
        r2 = np.clip(r2, 0, 1)
    keep = np.flatnonzero(r2.max(axis=1) >= 0.01)
    check(np.array_equal(keep, fit.keep) and
          np.array_equal(keep, np.flatnonzero(fit.r2.max(axis=1) >= 0.01)), "Retention mismatch")
    out = dict(full_r2=float(np.mean(list(by_view.values()))), mask_recomputed=True,
               r2_check_maxabs=float(np.max(np.abs(r2 - fit.r2))), raw_count=len(keep))
    if method == "cling":
        check(out["r2_check_maxabs"] < 1e-8, "CLING per-factor variance mismatch")
    for field, values in fit.saved_views.items():
        diff = float(np.max(np.abs(values - np.array(list(by_view.values())))))
        out[field + "_maxabs"] = diff
        if field == "var_expl_per_view_full":
            check(diff < 1e-8, "Full reconstruction mismatch")
    return dict(out, **{"r2_" + k: v for k, v in by_view.items()})


def adjusted(z, y):
    """Regress each coordinate on class indicators using all cells, including rare classes."""
    classes, codes = np.unique(y, return_inverse=True)
    check(1 < len(classes) < len(z), "Too few degrees of freedom")
    means = np.stack([z[codes == i].mean(0) for i in range(len(classes))])
    sst = np.square(z - z.mean(0)).sum(0)
    within = np.square(z - means[codes]).sum(0)
    return 1.0 - (within / (len(z) - len(classes))) / (sst / (len(z) - 1))


def forest(z, labels, seed):
    """Average five fold-specific macro-F1 scores on the full-cohort embedding."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold

    labels = np.asarray(labels, dtype=str)
    _, codes, counts = np.unique(labels, return_inverse=True, return_counts=True)
    use = np.flatnonzero(counts[codes] >= 5)
    x, y = z[use], labels[use]
    folds = []
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for i, (tr, te) in enumerate(split.split(x, y), 1):
        rf = RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed)
        pred = rf.fit(x[tr], y[tr]).predict(x[te])
        folds.append(dict(n=len(y), classes=len(np.unique(y)), fold=i,
                          score=float(f1_score(y[te], pred, average="macro")),
                          test_rows_sha=digest(use[te].astype("<i8"))))
    return folds


def official(row, fit, data):
    """Use the package scorer in its own environment, with no stratum restriction."""
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        env[key] = "2"
    python = Path(env["CLING_CONDA_ENVS"]) / "cling-multigrate/bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metrics.csv"
        env.update(JAX_PLATFORMS="cpu", NUMBA_CACHE_DIR=str(Path(tmp) / "numba"),
                   MPLCONFIGDIR=str(Path(tmp) / "mpl"))
        embedding = row["path"]
        if fit.reordered:
            # Preserve the common cell order when the scorer builds neighbour graphs.
            embedding = Path(tmp) / "aligned.npz"
            np.savez(embedding, Z=fit.z, samples=data.ids)
        subprocess.run(
            [str(python), "-I", "-B", str(SCORER), "scnmt", row["method"], str(embedding),
             str(data.proc / "covariates.tsv"), str(path), "--seed", str(row["seed"]),
             "--label", "celltype_coarse", "--batch", "embryo", "--preprocessed", str(data.proc)],
            env=env, check=True,
        )
        values = readcsv(path)
    check(len(values) == 10 and {v["metric"] for v in values} == set(BIO + BATCH),
          "Incomplete scIB panel")
    check(all(v["method"] == row["method"] and int(v["fit_seed"]) == row["seed"]
              and v["dataset"] == "scnmt" and v["scib_metrics"] == "0.5.9"
              and int(v["cells"]) == len(fit.z) and int(v["width"]) == fit.z.shape[1]
              and int(v["batches"]) == 24 for v in values), "scIB scorer metadata mismatch")
    return {v["metric"]: float(v["score"]) for v in values}


def composites(values):
    check(set(values) == set(BIO + BATCH), "Incomplete scIB components")
    check(all((-1.00001 if k == "ari" else -0.00001) <= v <= 1.00001 for k, v in values.items()),
          "Invalid scIB component")
    bio = float(np.mean([values[x] for x in BIO]))
    batch = float(np.mean([values[x] for x in BATCH]))
    return dict(bio=bio, batch=batch, overall=0.6 * bio + 0.4 * batch)


def metadata(row, fit, data):
    import sklearn

    return dict(method=row["method"], seed=row["seed"], embedding_sha=row["embedding_sha"],
                data_sha=data.hashes, K=fit.z.shape[1], native_sha=digest(fit.z),
                score_code_sha=sha(SCRIPT), scorer_sha=sha(SCORER),
                versions=dict(numpy=np.__version__, sklearn=sklearn.__version__,
                              pandas=pd.__version__, scipy=scipy.__version__,
                              python=sys.version.split()[0], scib_metrics="0.5.9"))


def record(out, row, fit, data, create=False):
    """Cache only deterministic inputs and scores. Read timings from the run manifest."""
    meta = metadata(row, fit, data)
    seed = row["seed"]
    path = out / "scores" / row["method"] / f"seed{seed}.json"
    if create and not path.exists():
        prediction = {t: forest(fit.z, data.cov[t].to_numpy(), seed) for t in TASKS}
        components = official(row, fit, data)
        composites(components)
        dump(path, dict(meta=meta, prediction=prediction, component=components))
    rec = json.loads(path.read_text())
    check(rec["meta"] == meta, "Score inputs, code or versions differ")
    check(set(rec["prediction"]) == set(TASKS), "Wrong prediction panel")
    for t, folds in rec["prediction"].items():
        check([f["fold"] for f in folds] == list(range(1, 6))
              and all((f["n"], f["classes"]) == TASKS[t] and 0 <= f["score"] <= 1 for f in folds),
              "Invalid prediction folds")
    rec["integration"] = composites(rec["component"])
    return rec


def loadings(fit):
    w = np.vstack([fit.W[k][:, fit.keep] for k in sorted(fit.W)])
    norm = np.linalg.norm(w, axis=0)
    check(np.all(norm > 0), "Zero loading vector")
    return w / (norm + 1e-12)


def stability(weights, scores, elbos):
    """Match retained loadings to the highest-ELBO fit or seed 0 if no ELBO was saved."""
    refs, matches = [], []
    for m in LINEAR:
        valid = [(elbos[m, s], -s) for s in SEEDS if elbos[m, s] is not None]
        check(not valid or len(valid) == len(SEEDS), "Incomplete ELBO coverage for " + m)
        ref = -max(valid)[1] if valid else 0
        for s in SEEDS:
            if s == ref:
                continue
            x, y = weights[m, ref], weights[m, s]
            cos = np.abs(x.T @ y)
            i, j = linear_sum_assignment(-cos)
            refs.append(dict(method=m, reference_seed=ref, other_seed=s,
                             reference_rule="max_elbo" if valid else "first", n_matches=len(i),
                             loading_stability=cos[i, j].mean()))
            for u, v in zip(i, j):
                matches.append(dict(method=m, reference_seed=ref, other_seed=s,
                                    reference_factor=u + 1, other_factor=v + 1, abs_cosine=cos[u, v],
                                    sign=int(np.sign(x[:, u] @ y[:, v])),
                                    signed_score_corr=scores[m, ref][:, u] @ scores[m, s][:, v]))
    return refs, matches


def diagnostics(row, fit, data):
    r = np.abs(np.corrcoef(fit.z.T))
    check(r.ndim == 2, "Redundancy requires at least two coordinates")
    np.fill_diagonal(r, 0)
    return dict(method=row["method"], seed=row["seed"], K=fit.z.shape[1], max_abs_r=r.max(),
                fit_seconds=row["fit_seconds"], peak_mib=row["peak_mib"], node=row["node"],
                final_elbo=fit.elbo, reordered=fit.reordered, embedding_sha=row["embedding_sha"],
                native_sha=digest(fit.z), **variance(row["method"], fit, data))


def aggregate(rows, data, out):
    per_seed, predictions, axes, main, scib = [], [], [], [], []
    weights, scores, elbos = {}, {}, {}
    versions = None
    for (m, s), row in rows.items():
        fit = fit_data(row, data)
        rec = record(out, row, fit, data)
        versions = rec["meta"]["versions"]
        per_seed.append(diagnostics(row, fit, data))
        key = dict(method=m, seed=s)
        if m in LINEAR:
            weights[m, s] = loadings(fit)
            centered = fit.z - fit.z.mean(0)
            scores[m, s] = centered / np.linalg.norm(centered, axis=0)
            elbos[m, s] = fit.elbo
        for t, folds in rec["prediction"].items():
            predictions.extend(dict(**key, outcome=t, **f) for f in folds)
            main.append(dict(table=2, block="prediction", outcome=t, **key,
                             score=np.mean([f["score"] for f in folds])))
        for t in sorted(TASKS):
            values = adjusted(fit.z, data.cov[t].to_numpy())
            best = values.argmax()
            axes.extend(dict(**key, task=t, factor=i + 1, adj_r2=value, maximum=i == best,
                             original_factor=(fit.keep[i] if m in LINEAR else i) + 1)
                        for i, value in enumerate(values))
            main.append(dict(table=2, block="recovery", outcome=t, **key, score=values[best]))
        for source, target in [("integration", main), ("component", scib)]:
            target.extend(dict(table=2, block=source, outcome=k, **key, score=v)
                          for k, v in sorted(rec[source].items()))

    folds = pd.DataFrame(predictions)
    check(folds.groupby(["outcome", "seed", "fold"]).test_rows_sha.nunique().eq(1).all(),
          "Unmatched prediction folds")
    refs, matches = stability(weights, scores, elbos)
    counts = []
    for task in TASKS:
        for label, group in data.cov.groupby(task):
            info = dict(task=task, label=label, n=len(group), pct=100 * len(group) / len(data.cov),
                        prediction_included=len(group) >= 5)
            if task == "stage":
                info["embryos"] = group.embryo.nunique()
            counts.append(info)
    coverage = [dict(view=k, n=len(x), p=x.shape[1], missing=np.isnan(x).sum(),
                     missing_pct=100 * np.isnan(x).mean(), sha256=data.hashes[k])
                for k, x in data.X.items()]
    mean_k = float(np.mean([item["K"] for item in per_seed if item["method"] == "cling"]))
    check(round(mean_k) == 10, "Multigrate width 10 no longer matches rounded CLING dimension")
    tab = out / "tables"
    hashes = {}
    for name, items in [("main_by_seed", main), ("scib_by_seed", scib), ("per_seed", per_seed),
                        ("loading_reference", refs), ("loading_matches", matches),
                        ("prediction_folds", folds), ("scnmt_all_factors", axes),
                        ("cohort_counts", counts), ("view_coverage", coverage)]:
        path = tab / (name + ".csv")
        publish(path, pd.DataFrame(items).to_csv(index=False, lineterminator="\n").encode())
        hashes[path.name] = sha(path)
    dump(tab / "selection.json", dict(case="scnmt", mean_cling_K=mean_k, rounded_cling_K=round(mean_k),
                                      widths_scored=[10], matched_available=True, displayed_width=10))
    dump(tab / "verification.json", dict(case="scnmt", versions=versions, input_sha=data.hashes,
              methods=list(METHODS), seeds=list(SEEDS), native_fits=len(per_seed),
              verified_scores=len(rows), mask_disagreements=[], score_code_sha=sha(SCRIPT),
              scorer_sha=sha(SCORER), tables=hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "aggregate"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    paths(parser)
    args = parser.parse_args()
    if args.action == "aggregate" and args.seed is not None:
        parser.error("Aggregation requires all seeds")
    rows = manifest(args.run, args.seed)
    data = verified_cohort(args.run, args.data, SEEDS if args.seed is None else [args.seed])
    out = args.run / "evaluation"
    if args.action == "score":
        for key, row in rows.items():
            record(out, row, fit_data(row, data), data, create=True)
            print("Verified scores", *key, flush=True)
    else:
        aggregate(rows, data, out)
        print(f"Verified {len(rows)} fits and scores in {out / 'tables'}")


if __name__ == "__main__":
    main()
