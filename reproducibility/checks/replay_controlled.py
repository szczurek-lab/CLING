"""Replay archived CLING stopping decisions without any raw observations or refits.

Run with an installed copy of CLING. Supply either or both controlled experiment
directories (or their incoming/ subdirectories). For example:

    python reproducibility/checks/replay_controlled.py --pbmc PBMC_DIR --real REAL_DIR --sensitivity

--real checks the three non-PBMC primary cohorts. --sensitivity adds the eight
GBM sensitivity arms. The separate validation split does not export full
checkpoint histories and is outside this check. Input directories stay local.

This tests the current monitor against saved ELBOs, cosine similarities and
reconstruction changes. It also checks the final 1% mask and ELBO against
the separate retention audit. It does not recompute the variational updates.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from cling.inference.monitor import Monitor

PRIMARY = ("evo", "scnmt", "gbm")
SENSITIVITY = ("K50", "K75", "e103", "e105", "e111", "e147", "e210", "e310")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(solver, nobs, width, cap):
    """Check all records through the first qualifying checkpoint of a completed fit."""
    log, trace = solver["log"], solver["trace"]
    stop = solver["n_iterations"]
    require(cap == 48000 and 0 < stop <= cap, "unexpected limit or stop")
    require(len(log) == len(trace) and len(log) * 250 == stop, "incomplete trace")
    monitor = Monitor(nobs)
    previous = None
    last_elbo = solver["initial"]
    require(math.isfinite(last_elbo), "invalid initial ELBO")
    for (t, elbo, decision), step in zip(log, trace):
        require(monitor.quick is None, "continued past the first eligible stop")
        require(step["t"] == t, "checkpoint times differ")
        require(math.isfinite(elbo) and elbo >= last_elbo, f"invalid ELBO trajectory at {t}")
        last_elbo = elbo

        strengths = step["r"]
        require(len(strengths) == width and all(0 <= v <= 1 for v in strengths),
                f"invalid variance fractions at {t}")
        kept = [k for k, v in enumerate(strengths) if v >= 0.01]
        require(kept == step["kept"], f"incorrect retention mask at {t}")
        diff = step["d"]
        if previous is None:
            require(diff is None, "unexpected initial comparison")
            passed = monitor.add(t, elbo, False, False, None, None, None, None)
        else:
            same = previous == kept
            require(diff["same_raw"] is same
                    and diff["entered"] == sorted(set(kept) - set(previous))
                    and diff["exited"] == sorted(set(previous) - set(kept)),
                    f"incorrect mask transition at {t}")
            require(not diff["valid"] or (previous and kept), "invalid fallback match")
            passed = monitor.add(t, elbo, diff["valid"], same, diff["Z_min"], diff["W_min"],
                                 diff["full_drift"], diff["retained_drift"])
        require(passed is decision, f"block decision differs at {t}")
        previous = kept

    require(last_elbo == solver["final_elbo"], "inconsistent final ELBO")
    require(monitor.quick == solver["quick"] == stop and monitor.standard == solver["standard"],
            "recorded stop does not satisfy the monitor")
    reason = "three_blocks" if monitor.standard == stop else "early_exit"
    require(solver["reason"] == ("qualified_at_cap" if stop == cap else reason),
            "incorrect stopping reason")
    return previous


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def dimensions(check, dataset):
    """Count observed scalar entries from the independent preprocessing audit."""
    if dataset == "pbmc":
        raw = json.loads((check / "raw.json").read_bytes())
        n = raw["nuclei"]
        views = raw["matrices"].values()
        require(all(v["missing"] == v["nonfinite"] == 0 for v in views),
                "PBMC inputs must be complete")
        return n, n * sum(v["selected"] for v in views)
    raw = json.loads((check / f"raw-{dataset}.json").read_bytes())
    views = raw["views"].values()
    (n,) = {v["shape"][0] for v in views}
    return n, sum(n * v["shape"][1] - v["missing"] for v in views)


def replay_dataset(root, case):
    incoming = root if root.name == "incoming" else root / "incoming"
    check = incoming / "check"
    pbmc = case == "pbmc"
    folder = incoming if pbmc else incoming / case
    dataset = "gbm" if case in SENSITIVITY else case
    n, nobs = dimensions(check, dataset)
    seeds = range(10 if case in SENSITIVITY else 25)
    rows = [r for r in records(folder / "manifest.csv") if r["method"] == "cling"]
    require(sorted(int(r["seed"]) for r in rows) == list(seeds), f"{case} seed coverage")
    width = int(case[1:]) if case in ("K50", "K75") else 30
    if not pbmc:
        audits = records(check / "retention" / "convergence" / case / "fits.csv")
        require(sorted(int(r["seed"]) for r in audits) == list(seeds), "audit seed coverage")
        indexed = {int(r["seed"]): r for r in audits}
        factors = defaultdict(dict)
        for row in records(check / "retention" / "full" / case / "factors.csv"):
            values = factors[int(row["seed"])]
            k = int(row["factor_1based"]) - 1
            require(k not in values and 0 <= k < width, "unexpected factor index")
            values[k] = float(row["max_r2"])

    sweeps, checkpoints = Counter(), 0
    for row in rows:
        seed = int(row["seed"])
        tag = f"{case} seed {seed}"
        payload = (folder / "runs" / str(seed) / "cling.json").read_bytes()
        fit = json.loads(payload)
        solver = fit["solver"]
        require(fit["seed"] == seed and fit["method"] == "cling" and fit["passed"] is True
                and row["ok"] == "True" and fit["initial_K"] == fit["K_full"] == width
                and fit["N"] == n == int(row["N"]) and fit.get("nobs", nobs) == nobs
                and row["embedding_sha"] == fit["embedding_sha"], f"{tag} metadata")
        try:
            kept = replay(solver, nobs, width, fit["ceiling"])
        except ValueError as exc:
            raise ValueError(f"{tag}: {exc}") from exc
        stop = solver["n_iterations"]
        require(kept == fit["kept"] and len(kept) == fit["K"] == int(row["K"])
                and solver["reason"] == row["reason"] and stop == int(row["sweeps"]),
                f"{tag} manifest mismatch")
        if pbmc:
            audit = json.loads((check / f"d2-{seed}.json").read_bytes())
            ref = [max(v) for v in audit["fitted_r2"]]
            digest = audit["solver_record_sha256"]
            require(audit["kept"] == kept and audit["seed"] == seed
                    and audit["n_iterations"] == stop, f"{tag} retention audit")
        else:
            audit = indexed[seed]
            ref = [factors[seed][k] for k in range(width)]
            digest = audit["fit_record_sha256"]
            require(fit["setting"] == case and int(audit["stop"]) == stop
                    and int(audit["nobs"]) == nobs, f"{tag} convergence audit")
        require(digest == hashlib.sha256(payload).hexdigest()
                and float(audit["final_elbo"]) == solver["final_elbo"]
                and audit["reason"] == solver["reason"], f"{tag} saved record mismatch")
        require(len(ref) == width and kept == [k for k, v in enumerate(ref) if v >= 0.01]
                and all(abs(v - w) < 1e-10 for v, w in zip(ref, solver["trace"][-1]["r"])),
                f"{tag} final variance mismatch")
        sweeps[stop] += 1
        checkpoints += len(solver["log"])
    counts = ", ".join(f"{n} x {t}" for t, n in sorted(sweeps.items()))
    print(f"{case}: {len(rows)} fits, {checkpoints} checkpoints, sweeps {counts}")
    return len(rows), checkpoints


def main():
    parser = argparse.ArgumentParser(description="Replay controlled CLING runs from local archives")
    parser.add_argument("--pbmc", type=Path)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    if not (args.real or args.pbmc):
        parser.error("supply --pbmc or --real")
    if args.sensitivity and not args.real:
        parser.error("--sensitivity requires --real")
    totals = []
    if args.pbmc:
        totals.append(replay_dataset(args.pbmc, "pbmc"))
    if args.real:
        cases = PRIMARY + SENSITIVITY if args.sensitivity else PRIMARY
        totals.extend(replay_dataset(args.real, case) for case in cases)
    print(f"Verified {sum(n for n, _ in totals)} fits and {sum(t for _, t in totals)} checkpoints.")


if __name__ == "__main__":
    main()
