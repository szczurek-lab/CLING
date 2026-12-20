"""Re-evaluate Appendix D.1 from the 300 unpruned linear CLING fits."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata


def normalize_ranks(x):
    ranks = rankdata(x, axis=0)
    ranks -= ranks.mean(axis=0)
    return ranks / np.maximum(np.linalg.norm(ranks, axis=0), 1e-120)


def scores(fit, truth):
    """Match retained factors one to one, then score features on the same pairs."""
    corr = np.abs(normalize_ranks(truth["Z"]).T @ normalize_ranks(fit["Z"]))
    overlap = []
    for m in range(3):
        loadings = np.abs(fit[f"W_M{m}"])
        planted = truth[f"support_M{m}"].astype(int)
        selected = (loadings > np.quantile(loadings, truth["sparsity"].item(), axis=0)).astype(int)
        common = planted.T @ selected
        overlap.append(common / (planted.sum(0)[:, None] + selected.sum(0) - common))
    jaccard = np.mean(overlap, axis=0)
    best = fit["r2"].max(axis=1)
    if not np.array_equal(best >= 0.01, fit["keep"]):
        raise ValueError("The saved 1% mask disagrees with explained variance")
    for threshold in (0, 0.25, 0.5, 1.0, 2.0, 5.0):
        indices = np.flatnonzero(best >= threshold / 100) if threshold else np.arange(len(best))
        if not len(indices):
            raise ValueError("No retained factors in a linear simulation")
        rows, cols = linear_sum_assignment(corr[:, indices], maximize=True)
        pair = rows, indices[cols]
        yield threshold, len(indices), len(rows), corr[pair].mean(), jaccard[pair].mean()


def collect(root, pilot=None):
    """The original run stored eight blocks separately. A fresh run needs only root."""
    with (root / "attempts.csv").open(newline="") as stream:
        linear = [r for r in csv.DictReader(stream)
                  if r["family"] == "Linear" and r["method"] == "cling"]
    expected = {(f"B{i:02d}", j) for i in (*range(13, 17), *range(21, 29)) for j in range(25)}
    if len(linear) != 300 or {(r["condition"], int(r["seed"])) for r in linear} != expected:
        raise ValueError("Expected 25 CLING seeds for each of the 12 linear settings")

    factors, results = [], []
    for r in linear:
        block = r["block"]
        if block != f"{r['condition']}-{int(r['seed']):02d}":
            raise ValueError(f"Incorrect block identifier {block}")
        folder = pilot if pilot and r["series"] == "pilot" else root
        path = folder / "runs" / block / "cling" / "fit.npz"
        if sha256(path.read_bytes()).hexdigest() != r["fit_sha256"]:
            raise ValueError(f"Fit checksum differs for {block}")
        with np.load(path, allow_pickle=False) as fit, \
                np.load(folder / "data" / f"{block}.truth.npz", allow_pickle=False) as truth:
            values = fit["r2"]
            if values.shape != (30, 3) or not np.isfinite(values).all():
                raise ValueError(f"Invalid variance shares for {block}")
            if truth["Z"].shape[1] != int(r["true_K"]):
                raise ValueError(f"Inconsistent planted count for {block}")
            for k, shares in enumerate(values):
                factors.append([block, k, *shares])
            for cut, count, matches, rho, jac in scores(fit, truth):
                dr, dj = rho - float(r["factor_recovery"]), jac - float(r["loading_jaccard"])
                if cut == 1 and (count != int(r["K_eff"]) or max(abs(dr), abs(dj)) > 1e-11):
                    raise ValueError(f"Recovery scores disagree for {block}")
                results.append([block, r["condition"], r["seed"], r["true_K"], cut, count,
                                int(count == int(r["true_K"])), matches, rho, jac, dr, dj])

    for name, header, rows in [
        ("factors.csv", "block,factor,r2_view0,r2_view1,r2_view2", factors),
        ("retention.csv", "block,condition,seed,true_K,threshold_pct,retained,exact,matched,"
                          "factor_recovery,loading_jaccard,delta_factor,delta_jaccard", results),
    ]:
        with (root / name).open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="directory with attempts.csv, data/ and runs/")
    cli.add_argument("--pilot", type=Path, help="separate archive for retained pilot blocks, if applicable")
    args = cli.parse_args()
    collect(args.root, args.pilot)
