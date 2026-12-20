"""Verify a saved simulation run without fitting models or rewriting its results."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[5] / "src"))
from design import VIEWS, fingerprint, load_np, schedule, sha  # noqa: E402
from scoring import score  # noqa: E402
from cling.inference.monitor import Monitor  # noqa: E402


def require(test, name, field):
    if not test:
        raise ValueError(f"{name}: inconsistent {field}")


def replay_stopping(info, nobs, name):
    """Apply the package monitor to the saved diagnostics at every checkpoint."""
    monitor = Monitor(nobs)
    record = info["stability"]
    require(len(record["log"]) == len(record["trace"]) > 0, name, "trace length")
    for (t, elbo, decision), row in zip(record["log"], record["trace"]):
        d = row["d"]
        args = (False, False, None, None, None, None) if d is None else (
            d["valid"], d["same_raw"], d["Z_min"], d["W_min"], d["full_drift"], d["retained_drift"]
        )
        require(row["t"] == t and monitor.add(t, elbo, *args) == decision, name, "checkpoint")
    require(monitor.quick == record["quick"] and monitor.standard == record["standard"], name, "stop")
    require(monitor.last == info["n_iterations"] == (monitor.quick or info["max_iter"]), name, "sweeps")
    require(info["converged"] == (monitor.quick is not None), name, "convergence")


def verify_block(case, rows, root):
    key = case["block"]
    require([r["method"] for r in rows] == case["order"], key, "method order")
    views = load_np(root / "data" / (key + ".npz"))
    truth = load_np(root / "data" / (key + ".truth.npz"))
    require(fingerprint(dict(views, **truth)) == case["fingerprint"], key, "data and truth")
    nobs = sum(v.size for v in views.values())
    returned = checked = 0
    worst = 0.
    for r in rows:
        method = r["method"]
        name = f"{key}/{method}"
        directory = root / "runs" / name
        worker = json.loads((directory / "worker.json").read_text())
        resources = json.loads((directory / "resources.json").read_text())
        require(worker["method"] == method and worker["block"] == key
                and worker["seed"] == int(r["seed"]) and worker["status"] == r["status"], name, "worker")
        require(",".join(map(str, worker["cpus"])) == r["cores"], name, "core placement")
        require(worker["fit_s"] == float(r["fit_seconds"]), name, "fitting time")
        peak = resources.get("peak_MiB", resources.get("peak_mib"))
        require(peak == float(r["peak_MiB"]), name, "peak RSS")
        if r["status"] != "returned":
            require(method == "mojitoo" and r["status"] == "no_embedding"
                    and not r["factor_recovery"] and not r["fit_sha256"], name, "non-return")
            continue
        file = directory / "fit.npz"
        require(sha(file) == worker["fit_sha256"] == r["fit_sha256"], name, "fit digest")
        fit = load_np(file)
        if "r2" in fit:
            raw = fit["r2"].max(axis=1) >= .01
            keep = raw.copy()
            if not raw.any():
                keep[np.argsort(-fit["r2"].max(axis=1))[0]] = True
            require(np.array_equal(raw, fit["raw"]) and np.array_equal(keep, fit["keep"]), name, "selection")
        if method.startswith("cling"):
            replay_stopping(worker["fit"], nobs, name)
            require(worker["fit"]["n_iterations"] == int(r["sweeps_or_epochs"])
                    and worker["fit"]["stop_reason"] == r["reason"], name, "termination")
            checked += 1
        weights = {v: fit["W_" + v] for v in VIEWS} if "r2" in fit else None
        stats = score(views, truth, method, fit["Z"], weights, fit["keep"])
        for field in ("K_true", "K_eff", "matched_pairs", "supported_factor_views",
                      "factor_recovery", "var_expl_total", "loading_jaccard",
                      "loading_precision", "loading_recall", "loading_f1"):
            if stats[field] is None:
                require(r[field] == "", name, field)
            else:
                delta = abs(stats[field] - float(r[field]))
                require(delta <= 1e-10, name, field)
                worst = max(worst, delta)
        returned += 1
    return returned, checked, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with runs/ and data/")
    parser.add_argument("--attempts", type=Path, help="defaults to ROOT/attempts.csv")
    parser.add_argument("--pilot", type=Path, help="optional original archive for pilot blocks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with (args.attempts or args.root / "attempts.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: (r["block"], int(r["position"])))
    grouped = {k: list(group) for k, group in groupby(rows, key=lambda r: r["block"])}
    cases = schedule()
    require(set(cases) == set(grouped), "run", "block coverage")

    def verify(key):
        group = grouped[key]
        root = args.pilot if args.pilot and group[0]["series"] == "pilot" else args.root
        return verify_block(cases[key], group, root)

    returned = checked = 0
    worst = 0.
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (n, stops, error) in enumerate(pool.map(verify, cases), 1):
            returned += n
            checked += stops
            worst = max(worst, error)
            if i % 100 == 0:
                print(f"{i} blocks, {returned} embeddings, {checked} stopping traces, "
                      f"max score difference {worst:.3g}", flush=True)
    print(f"Verified {len(rows)} attempts including {len(rows) - returned} non-returns.")


if __name__ == "__main__":
    main()
