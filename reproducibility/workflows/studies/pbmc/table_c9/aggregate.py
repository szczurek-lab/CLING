"""Score private native embeddings and aggregate 25 fits per method outside the fit timer.

Use evaluate.sbatch for the full PBMC workflow or run "aggregate.py selftest"
for a local synthetic test of matching, neighbourhoods, regression and aggregation.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
from summarize import METHODS  # noqa: E402

WF = SCRIPT.parents[3]
INPUTS = WF / "benchmarks/real_pbmc_multiome/data"
DATA = Path(os.environ.get("CLING_PBMC_DATA", INPUTS / "processed"))
MARK = Path(os.environ.get("CLING_PBMC_LABELS", INPUTS / "annotation/pbmc_marker_labels.tsv.gz"))
SCORER = WF / "analysis/single_cell.py"
CELLS = ("T", "Mono_CD14", "B", "Mono_CD16", "NK", "DC", "Platelet")
COUNTS = [4814, 4375, 1388, 588, 446, 352, 49]
N, KNN = sum(COUNTS), 15
SCIB = ("asw_label", "ari", "nmi", "clisi", "graph_connectivity")
MEASURES = ("fit_seconds", "peak_mib", "max_adj_r2") + SCIB
SEEDS = tuple(range(25))
VERSION = "0.5.9"


def check(ok, err):
    if not ok:
        raise ValueError(err)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def publish(path, text):
    # Publish a fully written file, allowing only an identical existing result.
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    blob = text.encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(blob)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            check(path.read_bytes() == blob, "different existing result: " + path.name)


def writecsv(path, rows):
    buf = io.StringIO(newline="")
    wr = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    publish(path, buf.getvalue())


def readcsv(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def manifest(path):
    rows = readcsv(path)
    check(rows, "empty run manifest")
    seen, seen_paths = set(), set()
    for r in rows:
        m, seed = r["method"], int(r["seed"])
        check(m in METHODS and seed in SEEDS, "unknown method/seed")
        check((m, seed) not in seen, "duplicate method/seed")
        seen.add((m, seed))
        r["seed"] = seed
        r["embedding"] = (path.parent / r["embedding"]).resolve()
        check(r["embedding"] not in seen_paths, "duplicated embedding path")
        seen_paths.add(r["embedding"])
    return rows


def labels():
    import pandas as pd

    with np.load(DATA / "view_rna.npz", allow_pickle=False) as f:
        names = f["samples"].astype(str)
    with np.load(DATA / "view_atac.npz", allow_pickle=False) as f:
        check(np.array_equal(names, f["samples"].astype(str)), "processed input order differs")
    y = pd.read_csv(MARK, sep="\t", index_col=0)["celltype_marker"]
    check(
        names.shape == (N,)
        and len(set(names)) == N
        and y.index.is_unique
        and set(names) == set(y.index),
        "cell alignment failed",
    )
    codes = pd.Categorical(y.reindex(names), categories=CELLS).codes.astype(np.int64)
    check(np.all(codes >= 0) and np.bincount(codes).tolist() == COUNTS, "unexpected class counts")
    return names, codes


def loadfit(row, names):
    with np.load(row["embedding"], allow_pickle=False) as f:
        check(
            np.array_equal(f["samples"].astype(str), names),
            "embedding order differs from processed input",
        )
        z = np.ascontiguousarray(f["Z"], dtype=np.float64)
        if "embedding_sha" in row:
            check(
                sha(row["embedding"]) == row["embedding_sha"], "embedding file has changed since fitting"
            )
        if "r2" in f:
            r2 = f["r2"]
            expected = np.flatnonzero(r2.max(axis=1) >= 0.01)
            if not len(expected):
                expected = np.array([r2.max(axis=1).argmax()])
            check(
                np.array_equal(f["kept"], expected) and np.array_equal(f["Z_full"][:, expected], z),
                "post-fit selection mismatch",
            )
    check(
        z.ndim == 2
        and z.shape[0] == len(names)
        and 1 <= z.shape[1] <= 30
        and np.isfinite(z).all()
        and (z.std(axis=0) > 0).all(),
        "invalid retained native coordinates",
    )
    if row["method"].startswith("multigrate-"):
        check(z.shape[1] == int(row["method"].split("-")[-1]), "wrong Multigrate width")
    return z


def official(row, z, names, targets):
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        env[key] = "2"
    python = Path(os.environ["CLING_CONDA_ENVS"]) / "cling-multigrate/bin/python"
    with tempfile.TemporaryDirectory(dir=targets) as tmp:
        path = Path(tmp) / "metrics.csv"
        env.update(
            JAX_PLATFORMS="cpu",
            NUMBA_CACHE_DIR=str(Path(tmp) / "numba"),
            MPLCONFIGDIR=str(Path(tmp) / "mpl"),
        )
        subprocess.run(
            [
                str(python),
                "-I",
                "-B",
                str(SCORER),
                "pbmc",
                row["method"],
                str(row["embedding"]),
                str(MARK),
                str(path),
                "--seed",
                str(row["seed"]),
                "--label",
                "celltype_marker",
            ],
            env=env,
            check=True,
        )
        values = readcsv(path)
    check(len(values) == 5 and {v["metric"] for v in values} == set(SCIB), "unexpected score panel")
    check(
        all(
            v["method"] == row["method"]
            and int(v["fit_seed"]) == row["seed"]
            and v["dataset"] == "pbmc"
            and v["scib_metrics"] == VERSION
            and int(v["cells"]) == len(names)
            and int(v["width"]) == z.shape[1]
            and int(v["batches"]) == 1
            for v in values
        ),
        "scorer metadata mismatch",
    )
    return {v["metric"]: float(v["score"]) for v in values}


def score_path(row, targets):
    return targets / row["method"] / ("seed%d.json" % row["seed"])


def metadata(row, z):
    return dict(
        method=row["method"],
        seed=row["seed"],
        K=z.shape[1],
        n=z.shape[0],
        embedding_sha256=sha(row["embedding"]),
        scorer_sha256=sha(SCORER),
        marker_sha256=sha(MARK) if MARK.exists() else "synthetic",
        scib_metrics=VERSION,
    )


def checked_score(path, ref):
    record = json.loads(path.read_text())
    check(all(record[k] == v for k, v in ref.items()), "stale score or wrong embedding: " + path.name)
    scores = record["native"]
    check(
        set(scores) == set(SCIB)
        and all(
            math.isfinite(s) and (-1.00001 if k == "ari" else -0.00001) <= s <= 1.00001
            for k, s in scores.items()
        ),
        "unexpected native metric value",
    )
    return scores


def score_one(row, names, targets):
    path = score_path(row, targets)
    z = loadfit(row, names)
    ref = metadata(row, z)
    if not path.exists():
        targets.mkdir(parents=True, exist_ok=True, mode=0o700)
        vals = official(row, z, names, targets)
        text = json.dumps(dict(ref, native=vals), allow_nan=False, sort_keys=True) + "\n"
        publish(path, text)
    checked_score(path, ref)
    print("scored", row["method"], row["seed"], flush=True)


def adjusted(z, y):
    # ANOVA on one coordinate at a time, with intercept and seven categories.
    x = z - z.mean(axis=0)
    n = len(y)
    count = np.bincount(y)
    mu = np.stack([x[y == i].mean(0) for i in range(len(count))])
    sst = np.square(x).sum(axis=0)
    r2 = (count[:, None] * np.square(mu)).sum(axis=0) / sst
    result = 1.0 - (1.0 - r2) * (n - 1) / (n - len(count))
    reference = 1.0 - (np.square(x - mu[y]).sum(0) / sst) * (n - 1) / (n - len(count))
    check(np.max(np.abs(result - reference)) < 1e-10, "adjusted R2 cross-check failed")
    return float(result.max())


def exact_neighbors(z, k=KNN, block=384):
    # Native Euclidean distance. Exclude self and break exact ties by row index.
    from scipy.spatial.distance import cdist

    x = np.ascontiguousarray(z, dtype=np.float64)
    n = len(x)
    check(k + 1 < n, "too few cells")
    norm = np.einsum("ij,ij->i", x, x)
    ans = np.empty((n, k), dtype=np.int32)
    tied = 0
    for a in range(0, n, block):
        b = min(a + block, n)
        d = x[a:b] @ x.T
        d *= -2.0
        d += norm
        d += norm[a:b, None]
        np.maximum(d, 0.0, out=d)
        d[np.arange(b - a), np.arange(a, b)] = np.inf
        c = np.argpartition(d, k, axis=1)[:, : k + 1]
        dc = np.take_along_axis(d, c, axis=1)
        ix = np.lexsort((c, dc), axis=1)
        top = np.take_along_axis(c, ix, axis=1)
        sd = np.take_along_axis(dc, ix, axis=1)
        cut = np.flatnonzero(sd[:, k - 1] == sd[:, k])
        for r in cut:
            top[r] = np.lexsort((np.arange(n), d[r]))[: k + 1]
        tied += len(cut)
        ans[a:b] = top[:, :k]
    check(
        not (ans == np.arange(n)[:, None]).any() and (np.diff(np.sort(ans, axis=1), axis=1) > 0).all(),
        "self or duplicate neighbours",
    )
    rows = np.linspace(0, n - 1, 10, dtype=int)
    dist = cdist(x[rows], x, metric="sqeuclidean")
    dist[np.arange(len(rows)), rows] = np.inf
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
    check(
        np.array_equal(np.sort(ans[rows], axis=1), np.sort(idx, axis=1)),
        "independent Euclidean neighbour check failed",
    )
    return ans, tied


def cross(method, normals, graphs):
    # Each pair contributes min(K_s,K_t) aligned correlations and one NN overlap.
    from scipy.optimize import linear_sum_assignment

    output, pool = [], []
    n, k = graphs[0].shape
    rows = np.arange(n)[:, None]
    index = np.zeros((n, n), dtype=np.bool_)
    for i in range(len(graphs) - 1):
        index[rows, graphs[i]] = True
        for j in range(i + 1, len(graphs)):
            hits = int(np.count_nonzero(index[rows, graphs[j]]))
            if i == 0 and j == 1:
                check(
                    hits == sum(len(set(a) & set(b)) for a, b in zip(graphs[i], graphs[j])),
                    "directed overlap cross-check failed",
                )
            c = np.abs(normals[i].T @ normals[j])
            p, q = linear_sum_assignment(-c)
            matched = c[p, q]
            check(len(matched) == min(c.shape) and np.max(matched) <= 1 + 1e-10, "alignment failed")
            pool.extend(matched)
            output.append(
                dict(
                    method=method,
                    left=i,
                    right=j,
                    matched=len(p),
                    median_abs_r=float(np.median(matched)),
                    nn15_hits=hits,
                    nn15_fraction=hits / (n * k),
                )
            )
        index[rows, graphs[i]] = False
    return output, pool


def method_stats(method, rows, names, y, scores):
    check(tuple(r["seed"] for r in rows) == SEEDS, "need 25 ordered seeds")
    per_seed, graphs, normals = [], [], []
    for r in rows:
        z = loadfit(r, names)
        ref = metadata(r, z)
        values = checked_score(score_path(r, scores), ref)
        sec, mem = float(r["fit_seconds"]), float(r["peak_mib"])
        check(all(math.isfinite(v) and v > 0 for v in [sec, mem]), "invalid resource measurement")
        g, tied = exact_neighbors(z)
        graphs.append(g)
        u = z - z.mean(axis=0)
        u /= np.linalg.norm(u, axis=0)
        normals.append(u)
        k = u.shape[1]
        red = float(np.abs((u.T @ u)[np.triu_indices(k, 1)]).mean()) if k > 1 else None
        row = dict(
            method=method,
            seed=r["seed"],
            node=r.get("node", ""),
            K=k,
            redundancy=red,
            fit_seconds=sec,
            peak_mib=mem,
            max_adj_r2=adjusted(z, y),
            **{col: values[col] for col in SCIB},
        )
        row.update(nn15_cutoff_ties=tied, embedding_sha256=ref["embedding_sha256"])
        per_seed.append(row)
    paired, matched = cross(method, normals, graphs)
    check(len(paired) == 300, "missing pairs")
    reds = [r["redundancy"] for r in per_seed if r["redundancy"] is not None]
    summary = dict(
        method=method,
        n=len(rows),
        K=float(np.median([r["K"] for r in per_seed])),
        stability=float(np.median(matched)),
        matched=len(matched),
        pairs=len(paired),
        nn15_percent=100.0 * sum(r["nn15_hits"] for r in paired) / (300 * KNN * len(names)),
        redundancy=float(np.mean(reds)) if len(reds) == len(rows) else None,
        redundancy_defined=len(reds),
    )
    for key in MEASURES:
        vals = [r[key] for r in per_seed]
        summary[key + "_mean"] = float(np.mean(vals))
        summary[key + "_sd"] = float(np.std(vals, ddof=1))
    # Repeat the matching in reverse orientation using a distance cost.
    from scipy.optimize import linear_sum_assignment

    independent = []
    for i, x in enumerate(normals):
        for other in normals[:i]:
            cc = np.abs(x.T @ other)
            a, b = linear_sum_assignment(1.0 - cc)
            independent.extend(cc[a, b])
    checked = dict(
        method=method,
        pooled_median=float(np.median(independent)),
        minimum=float(np.min(independent)),
        matches=len(independent),
    )
    check(
        len(matched) == checked["matches"]
        and abs(checked["pooled_median"] - summary["stability"]) < 1e-12,
        "independent stability check failed",
    )
    return {"seeds": per_seed, "pairs": paired, "summary": [summary], "matched_scores": [checked]}


def aggregate(rows, names, y, scores, report, method=None, verbose=True):
    included = (method,) if method else METHODS
    combined = dict(seeds=[], pairs=[], summary=[], matched_scores=[])
    for m in included:
        group = sorted((r for r in rows if r["method"] == m), key=lambda r: r["seed"])
        check(tuple(r["seed"] for r in group) == SEEDS, "need all 25 seeds for " + m)
        fingerprint = [
            (
                r["seed"],
                sha(r["embedding"]),
                sha(score_path(r, scores)),
                r["fit_seconds"],
                r["peak_mib"],
                r.get("node", ""),
            )
            for r in group
        ]
        for r, trace in zip(group, fingerprint):
            if "embedding_sha" in r:
                check(r["embedding_sha"] == trace[1], "stale manifest digest")
        folder = report / m
        index = folder / "audit.json"
        recipe = dict(
            method=m,
            inputs_sha256=hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest(),
            script_sha256=sha(SCRIPT),
            n=len(names),
            marker_sha256=sha(MARK) if MARK.exists() else "synthetic",
            scorer_sha256=sha(SCORER),
            scib_metrics=VERSION,
        )
        if index.exists():
            audit = json.loads(index.read_text())
            check(all(audit[k] == v for k, v in recipe.items()), "stale report for " + m)
            for name in combined:
                check(sha(folder / (name + ".csv")) == audit["digests"][name], "report digest mismatch")
        else:
            tables = method_stats(m, group, names, y, scores)
            for name in combined:
                writecsv(folder / (name + ".csv"), tables[name])
            recipe["digests"] = {name: sha(folder / (name + ".csv")) for name in combined}
            publish(index, json.dumps(recipe, sort_keys=True, allow_nan=False) + "\n")
        for name in combined:
            combined[name].extend(readcsv(folder / (name + ".csv")))
        if verbose:
            print("verified", m, "25 fits 300 pairs", flush=True)
    if not method:
        for name, table in combined.items():
            dest = report.parent / "check" if name == "matched_scores" else report
            writecsv(dest / (name + ".csv"), table)
    return combined


def selected(rows, seed=None, index=None):
    if index is not None:
        check(0 <= index < len(rows), "index must be a zero-based CSV row number")
        return [rows[index]]
    if seed is not None:
        sub = [r for r in rows if r["seed"] == seed]
        check(
            len(sub) == len(METHODS) and set(r["method"] for r in sub) == set(METHODS),
            "selected seed needs all seven methods",
        )
        return sub
    return rows


def selftest():
    # Synthetic-only, deterministic. No cluster files, no real labels, no scIB subprocess.
    n = 140
    rng = np.random.default_rng(42)
    y = np.arange(n) % 7
    z = rng.normal(size=(n, 4)) + y[:, None]
    X = np.eye(7)[y]
    est = X @ np.linalg.lstsq(X, z, rcond=None)[0]
    direct = 1 - np.square(z - est).sum(0) / (n - 7) / (np.square(z - z.mean(0)).sum(0) / (n - 1))
    check(abs(direct.max() - adjusted(z, y)) < 1e-12, "OLS test")
    g, ties = exact_neighbors(np.zeros((n, 2)))
    check(ties == n and np.array_equal(g[0], np.arange(1, 16)), "tie-break test")
    g, _ = exact_neighbors(z)
    distance = np.square(z[:, None, :] - z[None, :, :]).sum(axis=2)
    np.fill_diagonal(distance, np.inf)
    check(np.array_equal(g, np.argsort(distance, axis=1)[:, :15]), "nearest neighbour test")
    zz = z - z.mean(0)
    zz /= np.linalg.norm(zz, axis=0)
    pairs, pool = cross("test", [zz, zz[:, :3]], [g, g])
    check(
        len(pool) == 3 and min(pool) > 1 - 1e-12 and pairs[0]["nn15_fraction"] == 1.0,
        "variable width test",
    )
    names = np.arange(n).astype(str)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        scores, report = folder / "scores", folder / "report"
        path = folder / "manifest.csv"
        records = []
        for m in METHODS:
            k = int(m.split("-")[-1]) if m.startswith("multigrate") else 4
            x = rng.normal(size=(n, k))
            for s in SEEDS:
                z = x[:, rng.permutation(k)] * rng.choice([-1.0, 1.0], size=k)
                p = folder / (m + str(s) + ".npz")
                np.savez(p, Z=z, samples=names)
                row = dict(
                    method=m, seed=s, node="synthetic", embedding=str(p), fit_seconds=s + 1, peak_mib=40
                )
                records.append(row)
                rec = dict(metadata(row, z), native={name: s / 25.0 for name in SCIB})
                publish(score_path(row, scores), json.dumps(rec))
        writecsv(path, records)
        rows = manifest(path)
        check(
            len(selected(rows, seed=8)) == 7 and selected(rows, index=8)[0]["seed"] == 8,
            "seed selection",
        )
        aggregate(rows, names, y, scores, report, method="cling", verbose=False)
        tables = aggregate(rows, names, y, scores, report, verbose=False)
        check(
            tuple(len(tables[k]) for k in ("summary", "pairs", "seeds")) == (7, 2100, 175),
            "table lengths",
        )
        check(aggregate(rows, names, y, scores, report, verbose=False) == tables, "cached reports")
        for t in tables["summary"]:
            check(
                abs(float(t["stability"]) - 1) < 1e-12 and float(t["nn15_percent"]) == 100,
                "geometry invariant",
            )
            check(int(t["matched"]) == int(float(t["K"])) * 300, "match count")
            check(
                abs(float(t["fit_seconds_mean"]) - 13) < 1e-12
                and abs(float(t["fit_seconds_sd"]) - math.sqrt(1300 / 24)) < 1e-12,
                "mean/sample SD",
            )
            check(abs(float(t["ari_mean"]) - 0.48) < 1e-12, "score mean")
        checks = readcsv(folder / "check/matched_scores.csv")
        check(
            len(checks) == 7 and all(float(t["pooled_median"]) > 1 - 1e-12 for t in checks),
            "independent matching invariant",
        )
        for case in ("missing", "stale", "order"):
            try:
                if case == "missing":
                    aggregate(rows[1:], names, y, scores, report, method="cling", verbose=False)
                elif case == "stale":
                    aggregate(
                        [dict(rows[0], peak_mib="41")] + rows[1:],
                        names,
                        y,
                        scores,
                        report,
                        method="cling",
                        verbose=False,
                    )
                else:
                    loadfit(rows[0], names[::-1])
            except ValueError:
                continue
            raise RuntimeError("failed guard: " + case)
    print(
        "PASS synthetic 175 inputs, 2100 pairs, variable widths, tied neighbours, OLS, means/SD, cache and guards. Official scores mocked."
    )


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ["score", "aggregate"]:
        p = sub.add_parser(name)
        p.add_argument("manifest", type=Path)
        p.add_argument("scores", type=Path)
        if name == "score":
            opt = p.add_mutually_exclusive_group()
            opt.add_argument("--seed", type=int, choices=SEEDS)
            opt.add_argument("--index", type=int)
        else:
            p.add_argument("report", type=Path)
            p.add_argument("--method", choices=METHODS)
    sub.add_parser("selftest")
    args = ap.parse_args()
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        if args.command == "selftest":
            return selftest()
        rows = manifest(args.manifest)
        names, codes = labels()
        if args.command == "score":
            for row in selected(rows, args.seed, args.index):
                score_one(row, names, args.scores)
        else:
            aggregate(rows, names, codes, args.scores, args.report, args.method)


if __name__ == "__main__":
    main()
