"""Appendix D.2 and Table D.16 from controlled, unpruned PBMC fits.

The aggregate replay uses only masked column indices, explained variance,
sums of squares, and confusion counts. Cell-level data stay in CLING_WORK.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / "benchmarks/real_pbmc_multiome/data"
DATA = Path(os.environ.get("CLING_PBMC_DATA", BENCH / "processed"))
MARK = Path(os.environ.get("CLING_PBMC_LABELS", BENCH / "annotation/pbmc_marker_labels.tsv.gz"))
# Compare test assignments directly because file compression can add timestamps.
FOLD_HASHES = [
    "56983f142f4574c50fa1dd9d29de5c351e907dcfe9ecb989cd46ee60667cd1cd",
    "a0daf2bc379b9f09409ba26d89e1153767e2b536b4410ce1cb506f20b5b43087",
    "918f182fc5767b360a01ed9bbf1ab574175fcde32a672735b4c64b4035cd1c9f",
    "d25885f15d5565211a984af97f7b924f2c4d1296927db82d577358e331a6bdec",
    "ea49a744322010812e8c916793c2d2f8262254a202b2ca26ed6fb8ce392fd343",
]
TYPES = ["T", "Mono_CD14", "B", "Mono_CD16", "NK", "DC", "Platelet"]
COUNTS = [4814, 4375, 1388, 588, 446, 352, 49]
N, K, P = sum(COUNTS), 30, 2000
CUTS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    fingerprint = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def maxdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b))) if a.shape == b.shape else None


def replay_stop(solver):
    """Independently replay the locked consecutive-block rule from saved traces."""
    log, trace = solver["log"], solver["trace"]
    stop = int(solver["n_iterations"])
    require(
        len(log) == len(trace) == stop // 250 and 250 <= stop <= 48000 and stop % 250 == 0,
        "incomplete convergence history",
    )
    require(log[-1][1] == solver["final_elbo"], "last checkpoint differs from final ELBO")
    theta = math.acos(0.9999)
    n = N * P * 2
    checks = []
    streak = 0
    standard = quick = None
    flags_ok = True
    for j, ((t, loss, reported), row) in enumerate(zip(log, trace)):
        require(t == row["t"] == (j + 1) * 250 and math.isfinite(loss), "checkpoint mismatch")
        require(
            row["kept"] == np.flatnonzero(np.asarray(row["r"]) >= 0.01).tolist(),
            "inconsistent raw retention in trace",
        )
        passed = None
        if j:
            prev = log[j - 1][1]
            d = row["d"]
            diff = loss - prev
            eligible = (
                d["valid"]
                and d["same_raw"]
                and row["kept"] == trace[j - 1]["kept"]
                and bool(row["kept"])
                and diff >= -max(1e-10 * n, 128 * sys.float_info.epsilon * abs(prev))
                and abs(diff) < 5e-7 * 250 * n
            )
            if eligible:
                cos = [d["Z_min"], d["W_min"]]
                drift = [d["full_drift"], d["retained_drift"]]
                require(
                    all(abs(x) <= 1 + 1e-10 for x in cos)
                    and all(x >= 0 and math.isfinite(x) for x in drift),
                    "invalid checkpoint geometry",
                )
                checks.append([math.acos(min(1.0, max(-1.0, x))) for x in cos] + drift)
            else:
                checks.append(None)
        if t % 2000 == 0:
            passed = False
            if len(checks) == 8 and all(x is not None for x in checks):
                halves = [[math.fsum(a) for a in zip(*block)] for block in (checks[:4], checks[4:])]
                a, b = [max(h[:2]) for h in halves]
                passed = max(a, b) <= theta and max(max(h[2:]) for h in halves) <= 0.001
            checks = []
            streak = streak + 1 if passed else 0
            if standard is None and streak >= 3:
                standard = t
            if passed and quick is None:
                quiet = (
                    b <= 0.1 * theta
                    and (b <= 0.5 * a or b < 1e-6)
                    and abs(loss - log[j - 4][1]) < 1e-8 * 1000 * n
                )
                if streak >= 3 or quiet:
                    quick = t
        flags_ok = flags_ok and reported == passed
    return dict(
        stop=stop,
        quick=quick,
        standard=standard,
        flags_ok=flags_ok,
        qualified=(
            quick == stop == solver["quick"]
            and standard == solver["standard"]
            and flags_ok
            and solver["reason"] != "cap"
        ),
    )


def labels_and_folds(names):
    from sklearn.model_selection import StratifiedKFold

    labels = pd.read_csv(MARK, sep="\t", index_col=0)["celltype_marker"]
    require(
        labels.index.is_unique and set(names) == set(labels.index) and not labels.isna().any(),
        "label alignment failed",
    )
    y = pd.Categorical(labels.reindex(names), categories=TYPES).codes.astype(np.int64)
    require(min(y) >= 0 and np.bincount(y).tolist() == COUNTS, "unexpected reference labels")
    fixed = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros((N, 1)), y))
    hashes = [digest(test) for _, test in fixed]
    require(hashes == FOLD_HASHES, "test-fold hash mismatch")
    require(
        np.array_equal(np.sort(np.concatenate([t for _, t in fixed])), np.arange(N))
        and all(len(tr) + len(va) == N and not np.intersect1d(tr, va).size for tr, va in fixed),
        "incorrect fold partition",
    )
    return y, fixed, hashes


def classify(x, y, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    records = []
    for j, (tr, va) in enumerate(folds):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
        clf.fit(x[tr], y[tr])
        nit = int(max(clf[-1].n_iter_))
        require(
            clf[0].n_samples_seen_ == len(tr)
            and 0 < nit < 5000
            and clf[-1].tol == 1e-4
            and clf[-1].solver == "lbfgs",
            "logistic fit check failed",
        )
        cm = confusion_matrix(y[va], clf.predict(x[va]), labels=np.arange(len(TYPES)))
        require(cm.sum() == len(va) and cm.sum(1).min() >= 9, "wrong test counts")
        records.append(dict(fold=j, iterations=nit, confusion=cm.tolist()))
    return records


def project(x, assays):
    # Centring x and the assays supplies the intercept. Fit and measure on the same cells.
    a = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    valid = s > s[0] * max(a.shape) * np.finfo(float).eps
    residual, tss = {}, {}
    for view, (v, den) in assays.items():
        ss = float(np.square(u[:, valid].T @ v).sum())
        require(0 <= ss <= den * (1.0 + 1e-12), "projection variance outside range")
        residual[view], tss[view] = den - ss, den
    return dict(sse=residual, sst=tss)


def evaluate(root, seed):
    source = root / "private" / str(seed) / "cling.npz"
    status = root / "runs" / str(seed) / "cling.json"
    record = json.loads(status.read_text())
    solver = record["solver"]
    require(
        record["seed"] == seed
        and record["method"] == "cling"
        and record["initial_K"] == K
        and record["ceiling"] == 48000
        and record["prior_shape"] == 3
        and record["prior_rate"] == 1
        and record["embedding_sha"] == sha(source),
        "wrong seed, model settings or file digest",
    )
    keys = ("Z", "Z_full", "W_full_rna", "W_full_atac", "kept", "r2")
    with np.load(source, allow_pickle=False) as fit:
        arr = {key: fit[key] for key in keys}
        names = fit["samples"].astype(str)
        require(float(fit["final_elbo"]) == solver["final_elbo"], "last ELBO mismatch")
    kept, z, full = arr["kept"], arr["Z"], arr["Z_full"]
    require(
        names.shape == (N,)
        and len(set(names)) == N
        and full.shape == (N, K)
        and all(arr["W_full_" + v].shape == (P, K) for v in ("atac", "rna"))
        and arr["r2"].shape == (K, 2)
        and all(np.isfinite(arr[k]).all() for k in keys),
        "invalid output shape, identities or finite check",
    )
    require(
        kept.ndim == 1
        and np.issubdtype(kept.dtype, np.integer)
        and np.array_equal(kept, np.flatnonzero(arr["r2"].max(1) >= 0.01))
        and np.array_equal(z, full[:, kept])
        and kept.size,
        "saved 1% mask mismatch",
    )
    require(
        record["kept"] == kept.tolist()
        and record["K"] == len(kept)
        and record["N"] == N
        and record["z_digest"] == digest(z)
        and record["wr_digest"] == digest(arr["W_full_rna"][:, kept]),
        "fit result differs from saved posterior",
    )
    stop = replay_stop(solver)
    require(stop["qualified"], "invalid convergence history")
    y, folds, hashes = labels_and_folds(names)
    assays = {}
    per_factor = []
    for view in ("atac", "rna"):
        path = DATA / f"view_{view}.npz"
        with np.load(path, allow_pickle=False) as f:
            require(np.array_equal(f["samples"].astype(str), names), "processed view order mismatch")
            x = f["X"].astype(np.float64)
        require(
            x.shape == (N, P) and np.isfinite(x).all() and digest(x) == record["input_digest"][view],
            "wrong assay shape, finiteness or numerical input digest",
        )
        x -= x.mean(0)
        den = float(np.einsum("ij,ij->", x, x))
        assays[view] = (x, den)
        w = arr["W_full_" + view]
        per_factor.append(
            (2 * np.sum((full.T @ x) * w.T, axis=1) - (full * full).sum(0) * (w * w).sum(0)) / den
        )
    r2 = np.column_stack(per_factor)
    gap = maxdiff(r2, arr["r2"])
    require(
        gap < 1e-9 and all(np.array_equal(r2.max(1) >= cut, arr["r2"].max(1) >= cut) for cut in CUTS[1:]),
        "recomputed single-factor R2 or mask mismatch",
    )
    distinct = {}
    results = {}
    for cut in CUTS:
        keep = (r2.max(1) >= cut) if cut else np.ones(K, dtype=bool)
        require(keep.any(), "Empty selection for PBMC threshold")
        idx = tuple(np.flatnonzero(keep).tolist())
        if idx not in distinct:
            selected = full[:, keep]
            distinct[idx] = dict(
                indices=list(idx),
                varying=int((np.ptp(selected, axis=0) > 0).sum()),
                **project(selected, assays),
                folds=classify(selected, y, folds),
            )
        results[str(cut)] = distinct[idx]

    return dict(
        seed=seed,
        fixed=hashes,
        fitted_r2=arr["r2"].tolist(),
        cuts=results,
        final_elbo=solver["final_elbo"],
        n_iterations=solver["n_iterations"],
    )


def aggregate(records):
    """Derive table cells from pooled out-of-fold counts and view-wise residuals."""
    require([d["seed"] for d in records] == list(range(25)), "expected 25 ordered, unique fits")
    factors, cuts = [], []
    fold_support = {}
    for d in records:
        seed = d["seed"]
        r2 = np.array(d["fitted_r2"])
        require(
            d["fixed"] == FOLD_HASHES
            and r2.shape == (K, 2)
            and np.isfinite(r2).all()
            and (r2 >= 0).all()
            and (r2 <= 1).all(),
            "invalid folds or factor variances",
        )
        require(set(d["cuts"]) == {str(c) for c in CUTS}, "wrong thresholds")
        for i, (atac, rna) in enumerate(r2):
            factors.append(dict(seed=seed, factor=i, r2_max=max(atac, rna), r2_atac=atac, r2_rna=rna))
        for cut in CUTS:
            item = d["cuts"][str(cut)]
            idx = np.flatnonzero(r2.max(axis=1) >= cut).tolist() if cut else list(range(K))
            require(item["indices"] == idx and 0 <= item["varying"] <= len(idx), "invalid factor mask")
            if cut in (0.0025, 0.005):
                require(item == d["cuts"]["0.01"], "inconsistent 0.25–1% results")
            folds = item["folds"]
            require([v["fold"] for v in folds] == list(range(5)), "incomplete folds")
            cm = np.array([v["confusion"] for v in folds])
            require(
                cm.shape == (5, len(TYPES), len(TYPES))
                and cm.dtype.kind in "iu"
                and (cm >= 0).all()
                and cm.sum(0).sum(1).tolist() == COUNTS,
                "invalid confusion counts",
            )
            for j, fold in enumerate(cm):
                require(
                    np.array_equal(fold.sum(1), fold_support.setdefault(j, fold.sum(1))),
                    "test-fold counts changed",
                )
            pooled = cm.sum(0)
            tp, predicted = pooled.diagonal(), pooled.sum(0)
            recall = tp / np.array(COUNTS)
            ss = np.array([[item[key][v] for v in ("atac", "rna")] for key in ("sse", "sst")])
            require(
                np.isfinite(ss).all()
                and (ss[1] > 0).all()
                and (ss[0] >= 0).all()
                and (ss[0] <= ss[1]).all(),
                "invalid sums of squares",
            )
            row = dict(
                seed=seed,
                cut=cut,
                factors=len(idx),
                varying=item["varying"],
                ev_atac=1 - ss[0, 0] / ss[1, 0],
                ev_rna=1 - ss[0, 1] / ss[1, 1],
                ev_total=1 - ss[0].sum() / ss[1].sum(),
                balanced_accuracy=recall.mean(),
            )
            for key, values in [("recall", recall), ("tp", tp), ("predicted", predicted)]:
                row.update({f"{key}_{t}": v for t, v in zip(TYPES, values)})
            cuts.append(row)
    return {
        "types": pd.DataFrame(dict(cell_type=TYPES, cells=COUNTS)),
        "factors": pd.DataFrame(factors),
        "cuts": pd.DataFrame(cuts),
    }


def check_enrichment_inputs(records):
    """Match the two bundled analyses by seed, checkpoint and retained column."""
    evidence = HERE.parent / "enrichment/results"
    fits = pd.read_csv(evidence / "fit_checks.csv", float_precision="round_trip")
    variance = pd.read_csv(evidence / "magnitudes.csv", float_precision="round_trip")
    retained = variance.pivot(index=["seed", "source_factor"], columns="view", values="saved_r2")
    for d in records:
        seed = d["seed"]
        row = fits.loc[fits.seed == seed]
        require(
            len(row) == 1
            and row.stop.item() == d["n_iterations"]
            and row.final_elbo.item() == d["final_elbo"],
            "Different fits in D.2 and C.12",
        )
        block = retained.loc[seed].sort_index()
        ids = d["cuts"]["0.01"]["indices"]
        # The enrichment workflow numbers the original columns from 1.
        require(
            block.index.tolist() == [i + 1 for i in ids]
            and np.array_equal(block[["atac", "rna"]].to_numpy(), np.array(d["fitted_r2"])[ids]),
            "Different retained factors in D.2 and C.12",
        )


def verify(folder):
    records = json.loads((folder / "counts.json").read_text())
    tables = aggregate(records)
    if folder.resolve() == HERE:
        check_enrichment_inputs(records)
    for name, results in tables.items():
        stored = pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")
        pd.testing.assert_frame_equal(results, stored, atol=1e-14, rtol=1e-14)
    fits = tables["cuts"]
    means = fits.groupby("cut")[["ev_total", "balanced_accuracy", *[f"recall_{t}" for t in TYPES]]].mean()
    print((means * 100).round(3).to_string())
    at_one = fits.loc[fits.cut == 0.01]
    for t in ["DC", "Platelet"]:
        precision = at_one[f"tp_{t}"].sum() / at_one[f"predicted_{t}"].sum()
        print(f"At 1%, pooled {t} precision = {100 * precision:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run"])
    parser.add_argument("--results", type=Path, help="override aggregate directory")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.results or HERE)
        return
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    root = Path(os.environ["CLING_WORK"]) / "pbmc_native"
    folder = args.results or root / "threshold_sensitivity"
    os.umask(0o077)
    warnings.simplefilter("error", ConvergenceWarning)
    with threadpool_limits(limits=1):
        records = [evaluate(root, seed) for seed in range(25)]
    output = aggregate(records)
    folder.mkdir(parents=True, exist_ok=False)
    lines = [json.dumps(r, separators=(",", ":"), allow_nan=False, sort_keys=True) for r in records]
    (folder / "counts.json").write_text("[\n" + ",\n".join(lines) + "\n]\n")
    for name, df in output.items():
        df.to_csv(folder / (name + ".csv"), index=False)
    verify(folder)


if __name__ == "__main__":
    main()
