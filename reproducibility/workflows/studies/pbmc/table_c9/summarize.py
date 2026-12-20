"""Reconstruct Table C.9 and paired time ratios from disclosure-safe PBMC summaries."""

import argparse
import csv
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
METHODS = ("cling", "mofa", "muvi", "pca", "mojitoo-official", "multigrate-16", "multigrate-12")
SEEDS = range(25)
N, NEIGHBOURS = 12012, 15
METRICS = (
    "fit_seconds",
    "peak_mib",
    "max_adj_r2",
    "asw_label",
    "ari",
    "nmi",
    "clisi",
    "graph_connectivity",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows, fields):
    keys = [tuple(row[k] for k in fields) for row in rows]
    require(len(keys) == len(set(keys)), f"duplicate row for {fields}")
    return dict(zip(keys, rows))


def seed_rows(directory):
    rows = read(Path(directory) / "resources-by-seed.csv")
    fits = indexed(rows, ["method", "seed"])
    require(
        set(fits) == {(m, str(s)) for m in METHODS for s in SEEDS}, "expected all 175 method/seed pairs"
    )
    for seed in SEEDS:
        block = [fits[m, str(seed)] for m in METHODS]
        require(sorted(int(r["position"]) for r in block) == list(range(7)), "invalid within-seed order")
        require(len({r["block"] for r in block}) == 1, "methods were not paired by block")
    require(len({r["block"] for r in rows}) == 25, "missing or duplicated seed block")
    for method in METHODS:
        order = [int(fits[method, str(s)]["position"]) for s in SEEDS]
        require(all(order.count(k) in (3, 4) for k in range(7)), "unbalanced order")
    return fits


def paired_ratios(directory=HERE):
    """Median of within-seed time ratios, with CLING in the denominator."""
    fits = seed_rows(directory)
    return {
        m: median(
            float(fits[m, str(s)]["fit_seconds"]) / float(fits["cling", str(s)]["fit_seconds"])
            for s in SEEDS
        )
        for m in METHODS
        if m != "cling"
    }


def build(directory=HERE):
    directory = Path(directory)
    fits = seed_rows(directory)
    pairs = indexed(read(directory / "pairs.csv"), ["method", "left", "right"])
    expected = {(m, str(i), str(j)) for m in METHODS for i, j in combinations(SEEDS, 2)}
    require(set(pairs) == expected, "expected exactly 300 unordered fit pairs per method")
    pooled = indexed(read(directory / "diagnostics.csv"), ["method"])
    repeated = indexed(read(directory / "matched_scores.csv"), ["method"])
    require(set(pooled) == set(repeated) == {(m,) for m in METHODS}, "invalid stability panel")
    result = []
    for method in METHODS:
        group = [fits[method, str(s)] for s in SEEDS]
        widths = [int(r["K"]) for r in group]
        require(all(2 <= k <= 30 for k in widths), "invalid retained dimension")
        if method.startswith("multigrate-"):
            require(set(widths) == {int(method.split("-")[1])}, "inconsistent Multigrate width")
        hits = 0
        matches = 0
        for i, j in combinations(SEEDS, 2):
            pair = pairs[method, str(i), str(j)]
            h, k = int(pair["nn15_hits"]), int(pair["matched"])
            require(0 <= h <= N * NEIGHBOURS and k == min(widths[i], widths[j]), "invalid pair counts")
            require(
                isclose(float(pair["nn15_fraction"]), h / (N * NEIGHBOURS), abs_tol=1e-14),
                "overlap mismatch",
            )
            require(0 <= float(pair["median_abs_r"]) <= 1 + 1e-12, "invalid matched correlation")
            hits += h
            matches += k
        # The pooled median weights each matched coordinate once. Per-pair medians
        # cannot reconstruct it, particularly when the widths vary between seeds.
        primary = pooled[method,]
        independent = repeated[method,]
        stability = float(primary["stability"])
        require(
            matches == int(primary["matched"]) == int(independent["matches"]), "matched count mismatch"
        )
        require(
            isclose(stability, float(independent["pooled_median"]), rel_tol=0, abs_tol=1e-12)
            and 0 <= float(independent["minimum"]) <= stability + 1e-12
            and 0 <= stability <= 1 + 1e-12,
            "pooled stability mismatch",
        )
        redundancy = [float(r["redundancy"]) for r in group]
        require(all(0 <= x <= 1 + 1e-12 for x in redundancy), "invalid redundancy")
        row = dict(
            method=method,
            median_K=median(widths),
            stability=stability,
            nn15_percent=100 * hits / (300 * N * NEIGHBOURS),
            redundancy=mean(redundancy),
        )
        for key in METRICS:
            values = [float(r[key]) for r in group]
            if key in ("fit_seconds", "peak_mib"):
                require(all(isfinite(v) and v > 0 for v in values), f"invalid {key}")
            else:
                lower = -1 if key in ("ari", "max_adj_r2") else 0
                require(all(lower - 1e-6 <= v <= 1 + 1e-6 for v in values), f"invalid {key}")
            row[key + "_mean"], row[key + "_sd"] = mean(values), stdev(values)
        result.append(row)
    return result


def export(source, destination):
    """Sanitize a private run. Release only statistics and anonymous block indices."""
    directory = Path(source)
    report = directory / "report"
    manifest = indexed(read(directory / "manifest.csv"), ["method", "seed"])
    records = []
    blocks = {}
    for score in read(report / "seeds.csv"):
        key = score["method"], score["seed"]
        run = manifest.pop(key)
        require(
            run["embedding_sha"] == score["embedding_sha256"]
            and run["node"] == score["node"]
            and run["ok"] == "True"
            and int(run["N"]) == N,
            "scores and manifest disagree",
        )
        require(
            all(float(run[k]) == float(score[k]) for k in ("fit_seconds", "peak_mib", "K")),
            "stale resource or dimension data",
        )
        block = blocks.setdefault((run["node"], run["job"]), len(blocks))
        records.append(
            dict(
                method=key[0],
                seed=key[1],
                K=score["K"],
                position=run["position"],
                block=block,
                redundancy=score["redundancy"],
                **{k: score[k] for k in METRICS},
            )
        )
    require(not manifest, "manifest and score rows disagree")
    destination.mkdir(parents=True, exist_ok=False)
    write(destination / "resources-by-seed.csv", records)
    for path, filename, fields in [
        (
            report / "pairs.csv",
            "pairs.csv",
            ("method", "left", "right", "matched", "median_abs_r", "nn15_hits", "nn15_fraction"),
        ),
        (report / "summary.csv", "diagnostics.csv", ("method", "stability", "matched")),
        (
            directory / "check/matched_scores.csv",
            "matched_scores.csv",
            ("method", "pooled_median", "minimum", "matches"),
        ),
    ]:
        write(destination / filename, [{k: row[k] for k in fields} for row in read(path)])
    actual = build(destination)
    expected = indexed(read(report / "summary.csv"), ["method"])
    for row in actual:
        for key, value in row.items():
            if key != "method":
                reference = expected[row["method"],]["K" if key == "median_K" else key]
                require(
                    isclose(value, float(reference), rel_tol=1e-12, abs_tol=1e-12),
                    f"summary mismatch: {key}",
                )
    write(destination / "table-c9.csv", actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-run", type=Path, help="directory with the private report, manifest and checks"
    )
    parser.add_argument("--directory", type=Path, help="summary directory, must be new with --from-run")
    parser.add_argument(
        "--check", action="store_true", help="compare with the saved table without writing"
    )
    args = parser.parse_args()
    folder = args.directory or HERE
    if args.from_run:
        if not args.directory or args.check:
            parser.error("--from-run requires a new --directory and cannot be combined with --check")
        export(args.from_run, folder)
    else:
        results = build(folder)
        table = folder / "table-c9.csv"
        if args.check:
            saved = indexed(read(table), ["method"])
            require(set(saved) == {(m,) for m in METHODS}, "unexpected Table C.9 methods")
            for row in results:
                for key, value in row.items():
                    if key != "method":
                        require(
                            isclose(
                                value, float(saved[row["method"],][key]), rel_tol=1e-12, abs_tol=1e-12
                            ),
                            f"stale Table C.9: {row['method']} {key}",
                        )
        else:
            write(table, results)
    print("Median of 25 paired fitting-time ratios (method / CLING)")
    for method, ratio in paired_ratios(folder).items():
        print(f"{method:20s} {ratio:.4f}")


if __name__ == "__main__":
    main()
