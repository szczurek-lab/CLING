"""Score matched Evo-Devo embeddings for Table 1 and Appendix C.1.

The forests use the full-cohort embeddings. Only the supervised prediction
step is cross-validated. The input, fit and trajectory files stay private.
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import f_oneway, false_discovery_control, spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[3]))
from studies.evo_devo.controlled import paths  # noqa: E402
from studies.evo_devo.controlled.paths import FEATURES, METHODS, N, SEEDS, VIEWS, require, sha  # noqa: E402
from studies.evo_devo.benchmark_scores.controlled import SPECIES  # noqa: E402

LINEAR = ("cling", "mofa", "muvi", "pca")
TASKS = ("age", "species")
VERSIONS = dict(numpy=np.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, python=sys.version.split()[0])


def publish(path, payload):
    """Allow identical replays, refusing to replace different evidence."""
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(payload.encode())
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            require(path.read_bytes() == payload.encode(), f"Different existing {path.name}")


def dump(path, values):
    publish(path, json.dumps(values, sort_keys=True, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def manifest(root, seed):
    with (root / "manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["method"], int(row["seed"])) for row in rows]
    require(len(set(keys)) == len(keys) and set(keys) == set(itertools.product(METHODS, SEEDS)),
            "Missing or duplicate fit")
    return {key: row for key, row in zip(keys, rows) if seed is None or key[1] == seed}


def indexed(path):
    frame = pd.read_csv(path, sep="\t", index_col=0)
    require(not frame.index.hasnans, "Missing sample identifiers")
    frame.index = frame.index.astype(str)
    require(frame.index.is_unique, "Duplicate sample identifiers")
    return frame


def cohort(root, proc, seeds):
    files = {v: proc / f"view_{v}.tsv" for v in VIEWS}
    files["covariates"] = proc / "covariates.tsv"
    hashes = {k: sha(f) for k, f in files.items()}
    for seed in seeds:
        record = json.loads((root / "runs" / str(seed) / "finished.json").read_text())
        require(all(record["fingerprints"].get(f.name) == hashes[k] for k, f in files.items()),
                "Scoring inputs differ from the measured fit inputs")
    matrices = {}
    for view in VIEWS:
        frame = indexed(files[view])
        if not matrices:
            ids = frame.index
        require(set(frame.index) == set(ids), "Inconsistent view coverage")
        x = frame.reindex(ids).to_numpy(dtype=float)
        require(x.shape == (N, FEATURES) and np.isfinite(x).all(), "Unexpected shape or missing values")
        matrices[view] = x - x.mean(axis=0)
    cov = indexed(files["covariates"])
    require(set(ids) == set(cov.index) and cov.species.value_counts().to_dict() == SPECIES, "Wrong cohort")
    for label, n in SPECIES.items():
        require(sorted(cov.loc[cov.species == label, "age"]) == list(range(1, n + 1)), "Wrong stage indices")
    return SimpleNamespace(ids=ids, cov=cov.reindex(ids), X=matrices, hashes=hashes)


def fit_data(root, method, seed, row, data):
    path = root / "private" / str(seed) / (method + ".npz")
    require(root / row["embedding"] == path and sha(path) == row["embedding_sha"], "Incorrect fit file")
    with np.load(path, allow_pickle=False) as f:
        ids = pd.Index(f["samples"].astype(str))
        require(ids.is_unique and set(ids) == set(data.ids), "Wrong samples in embedding")
        ix = ids.get_indexer(data.ids)
        raw = f["Z"]
        require(digest(raw) == row["z_digest"], "Incorrect native coordinates")
        z = np.asarray(raw, dtype=float)[ix]
        require(z.shape == (N, int(row["K"])) and 1 <= z.shape[1] <= 30
                and np.isfinite(z).all() and (z.std(axis=0) > 0).all(), "Invalid embedding")
        if method.startswith("multigrate-"):
            require(z.shape[1] == int(method.split("-")[1]), "Incomplete Multigrate embedding")
        fit = SimpleNamespace(z=z, elbo=None)
        if method in LINEAR:
            fit.full, fit.keep = f["Z_full"].astype(float)[ix], f["kept"]
            require(fit.full.shape == (N, 30) and np.isfinite(fit.full).all()
                    and np.issubdtype(fit.keep.dtype, np.integer)
                    and np.array_equal(fit.keep, np.unique(fit.keep))
                    and fit.keep.size == z.shape[1] and fit.keep.min() >= 0 and fit.keep.max() < 30
                    and np.array_equal(fit.full[:, fit.keep], z), "Invalid retained columns")
            fit.W = {v: np.asarray(f["W_full_" + v], dtype=float) for v in VIEWS}
            require(all(w.shape == (FEATURES, 30) and np.isfinite(w).all() for w in fit.W.values()),
                    "Invalid loadings")
            fit.r2 = f["r2"]
            fit.by_view = f["var_expl_per_view_full"]
            if "final_elbo" in f:
                fit.elbo = float(f["final_elbo"].item())
            require(method != "cling" or (fit.elbo is not None and np.isfinite(fit.elbo)),
                    "Missing CLING ELBO")
    return fit


def variance(method, fit, matrices):
    """Full-model in-sample reconstruction, with one vote per organ."""
    linear = method in LINEAR
    z = fit.full if linear else fit.z
    if not linear:
        require(np.linalg.matrix_rank(z) == z.shape[1], "Rank-deficient OLS design")
        inverse = np.linalg.pinv(z)
    view_scores, gains = {}, []
    for organ, x in matrices.items():
        total = np.square(x).sum()
        require(total > 0, "Zero organ variance")
        if linear:
            w = fit.W[organ]
            predicted = z @ w.T
            # Reduction in SSE using only factor j: 2<X,z_j w_j'> - ||z_j w_j'||².
            gain = 2 * np.sum((z.T @ x) * w.T, axis=1)
            gain -= np.sum(z * z, axis=0) * np.sum(w * w, axis=0)
            gains.append(gain / total)
        else:
            predicted = z @ (inverse @ x)
            require(np.max(np.abs(z.T @ (x - predicted))) <= 1e-6 * max(1, np.max(np.abs(z.T @ x))),
                    "OLS normal equations failed")
        view_scores["r2_" + organ] = 1 - np.square(x - predicted).sum() / total
    values = list(view_scores.values())
    result = dict(full_r2=np.mean(values), **view_scores)
    if not linear:
        return result, None
    r2 = np.column_stack(gains)
    if method == "cling":
        r2 = np.clip(r2, 0, 1)
    require(fit.r2.shape == r2.shape and np.isfinite(fit.r2).all() and fit.by_view.shape == (len(values),)
            and np.allclose(fit.by_view, values, rtol=0, atol=1e-8), "Wrong saved reconstruction")
    keep = np.flatnonzero(r2.max(axis=1) >= 0.01)
    require(np.array_equal(keep, fit.keep) and np.array_equal(keep, np.flatnonzero(fit.r2.max(axis=1) >= 0.01)),
            "Factor selection does not match the one-percent rule")
    err = np.max(np.abs(r2 - fit.r2))
    require(method != "cling" or err < 1e-8, "Inconsistent CLING factor contributions")
    return dict(result, mask_recomputed=True, raw_count=len(keep), r2_check_maxabs=err), r2[keep]


def forest(z, labels, task, seed):
    """Score one full-cohort embedding with five matched downstream folds."""
    regression = task == "age"
    y = np.asarray(labels, dtype=float if regression else str)
    splitter = KFold if regression else StratifiedKFold
    model = RandomForestRegressor if regression else RandomForestClassifier
    records = []
    for j, (tr, te) in enumerate(splitter(n_splits=5, shuffle=True, random_state=seed).split(z, y), 1):
        rf = model(n_estimators=300, n_jobs=1, random_state=seed)
        pred = rf.fit(z[tr], y[tr]).predict(z[te])
        score = r2_score(y[te], pred) if regression else f1_score(y[te], pred, average="macro")
        records.append(dict(n=len(y), classes=None if regression else len(np.unique(y)), fold=j,
                            score=score, test_rows_sha=digest(te.astype("<i8"))))
    return records


def predictions(root, method, seed, row, data, z, create):
    path = root / "evaluation" / "scores" / method / f"seed{seed}.json"
    meta = dict(method=method, seed=seed, data_sha=data.hashes, embedding_sha=row["embedding_sha"],
                score_code_sha=sha(SCRIPT), versions=VERSIONS)
    if create and not path.exists():
        scores = {t: forest(z, data.cov[t], t, seed) for t in TASKS}
        dump(path, dict(meta=meta, prediction=scores))
    saved = json.loads(path.read_text())
    require(saved["meta"] == meta, "Scores do not match these inputs, scorer or environment")
    require(set(saved["prediction"]) == set(TASKS), "Wrong prediction outcomes")
    for t in TASKS:
        folds = saved["prediction"][t]
        require([f["fold"] for f in folds] == list(range(1, 6))
                and all(f["n"] == N and np.isfinite(f["score"]) for f in folds), "Invalid fold scores")
    return saved["prediction"]


def associations(z, cov):
    """Select each coordinate by pooled association and orient stage only once."""
    age, species = cov.age.to_numpy(dtype=float), cov.species.to_numpy()
    axes = []
    for j, x in enumerate(z.T, 1):
        rho, p = spearmanr(x, age)
        groups = [x[species == label] for label in SPECIES]
        f, sp = f_oneway(*groups)
        eta = sum(len(g) * (g.mean() - x.mean())**2 for g in groups) / np.square(x - x.mean()).sum()
        require(np.isfinite([rho, p, f, sp, eta]).all(), "Invalid factor association")
        axes.append(dict(factor=j, age_rho=rho, age_p=p, species_F=f, species_eta2=eta, species_p=sp))
    stage = max(axes, key=lambda a: abs(a["age_rho"]))
    group = max(axes, key=lambda a: a["species_eta2"])
    direction = 1 if stage["age_rho"] >= 0 else -1
    oriented = z[:, stage["factor"] - 1] * direction
    within = {s: spearmanr(age[species == s], oriented[species == s]).statistic for s in SPECIES}
    signal = dict(species_eta2=group["species_eta2"], species_factor=group["factor"],
                  stage_factor=stage["factor"], stage_rho=abs(stage["age_rho"]), stage_sign=direction)
    return signal, within, oriented, axes


def factor_table(seed, axes, kept, r2):
    """Two covariates times every retained factor form a single BH family."""
    df = pd.DataFrame(axes)
    q = false_discovery_control(np.r_[df.age_p, df.species_p], method="bh")
    df["age_q"], df["species_q"] = np.split(q, 2)
    df["stage_color"] = np.sign(df.age_rho) * -np.log10(np.maximum(df.age_q, 1e-300))
    df["species_color"] = -np.log10(np.maximum(df.species_q, 1e-300))
    df["original_factor"] = kept + 1
    df[list(VIEWS)] = r2
    df["top_organ"] = np.asarray(VIEWS)[r2.argmax(axis=1)]
    df["total"] = r2.sum(axis=1)
    df["specificity"] = r2.max(axis=1) / df.total
    df["seed"] = seed
    df = df.sort_values("total", ascending=False, kind="stable")
    df["plot_order"] = np.arange(1, len(df) + 1)
    return df


def aggregate(root, rows, data):
    main, folds, resources, maxima, within, trajectories = [], [], [], [], [], []
    factors, oriented = {}, {}
    for (m, s), row in rows.items():
        fit = fit_data(root, m, s, row, data)
        key = dict(method=m, seed=s)
        pred = predictions(root, m, s, row, data, fit.z, create=False)
        for t, results in pred.items():
            folds.extend(dict(**key, outcome=t, **f) for f in results)
            main.append(dict(table=1, block="prediction", outcome=t, **key,
                             score=np.mean([f["score"] for f in results])))
        var, r2 = variance(m, fit, data.X)
        signal, by_species, oriented[m, s], axes = associations(fit.z, data.cov)
        maxima.append(dict(**key, **signal))
        within.append(dict(**key, factor=signal["stage_factor"], **by_species))
        if m == "cling":
            factors[s] = factor_table(s, axes, fit.keep, r2)
        resources.append(dict(**key, K=fit.z.shape[1], fit_seconds=float(row["fit_seconds"]),
                              peak_mib=float(row["peak_mib"]), node=row["node"], final_elbo=fit.elbo,
                              embedding_sha=row["embedding_sha"], stage_rho=signal["stage_rho"],
                              species_eta2=signal["species_eta2"], **var))
    fits = pd.DataFrame(resources)
    folds = pd.DataFrame(folds)
    require(folds.groupby(["seed", "outcome", "fold"]).test_rows_sha.nunique().eq(1).all(),
            "Unmatched evaluation folds")
    cling = fits[fits.method == "cling"].set_index("seed").sort_index()
    reference = cling.final_elbo.idxmax()
    mean_k = cling.K.mean()
    require(round(mean_k) == 25, "Multigrate width 25 no longer matches rounded CLING count")
    clock, signals = pd.DataFrame(within), pd.DataFrame(maxima)
    for table in (signals, clock):
        table["representative"] = False
        table["rule"] = "median_global_abs_rho"
    for m in METHODS:
        series = signals[signals.method == m].set_index("seed").sort_index().stage_rho
        seed = reference if m == "cling" else (series - series.median()).abs().idxmin()
        for table in (signals, clock):
            mask = table.method == m
            table.loc[mask, "representative"] = table.loc[mask, "seed"].eq(seed)
            table.loc[mask, "rule"] = "max_elbo" if m == "cling" else "median_global_abs_rho"
        factor = int(clock.loc[(clock.method == m) & (clock.seed == seed), "factor"].item())
        for val, sp, age in zip(oriented[m, seed], data.cov.species, data.cov.age):
            trajectories.append(dict(method=m, seed=seed, factor=factor, species=sp,
                                     stage_index=age, oriented_score=val))

    counts = [dict(task="species", label=label, n=len(g), pct=100 * len(g) / N,
                   prediction_included=True, min_age=g.age.min(), max_age=g.age.max())
              for label, g in data.cov.groupby("species")]
    out = root / "evaluation"
    publish(out / "private" / "C8_trajectories.csv", pd.DataFrame(trajectories).to_csv(index=False))
    tab = out / "tables"
    hashes = {}
    for name, items in [("main_by_seed", main), ("per_seed", fits), ("prediction_folds", folds),
                        ("C6_by_seed", clock), ("C6_representative", clock[clock.representative]),
                        ("C7_concentration_by_seed", signals), ("C9_C10_representative", factors[reference]),
                        ("cohort_counts", counts)]:
        path = tab / (name + ".csv")
        publish(path, pd.DataFrame(items).to_csv(index=False, lineterminator="\n"))
        hashes[path.name] = sha(path)
    dump(tab / "selection.json", dict(case="evo", mean_cling_K=mean_k, rounded_cling_K=round(mean_k),
                                      matched_available=True, displayed_width=25))
    dump(tab / "verification.json", dict(case="evo", versions=VERSIONS, input_sha=data.hashes,
              methods=list(METHODS), seeds=list(SEEDS), native_fits=len(fits), verified_scores=len(rows),
              mask_disagreements=[], score_code_sha=sha(SCRIPT), tables=hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "aggregate"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.action == "aggregate" and args.seed is not None:
        parser.error("Aggregation requires all seeds")
    root = args.run or paths.run_dir()
    rows = manifest(root, args.seed)
    data = cohort(root, args.data or paths.data_dir(), SEEDS if args.seed is None else [args.seed])
    if args.action == "score":
        for (m, s), row in rows.items():
            fit = fit_data(root, m, s, row, data)
            predictions(root, m, s, row, data, fit.z, create=True)
            print("Verified scores", m, s, flush=True)
    else:
        aggregate(root, rows, data)
        print(f"Verified {len(rows)} fits and scores")


if __name__ == "__main__":
    main()
