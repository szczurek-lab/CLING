"""Recompute Evo-Devo Table C.5 and median within-block time ratios."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = ("cling", "mofa", "muvi", "pca", "mojitoo-official", "multigrate-16", "multigrate-25")
METRICS = ["k", "r2", "wall_s", "peak_rss_mib"]
ORGANS = ["brain", "cerebellum", "heart", "liver", "testis"]
SEEDS = range(25)


def seed_rows(directory=HERE):
    """Require the reported fits, keeping their original positions within each timed allocation."""
    fits = pd.read_csv(directory / "fit-diagnostics-by-seed.csv", float_precision="round_trip")
    expected = pd.MultiIndex.from_product([METHODS, SEEDS], names=["method", "seed"])
    actual = fits.set_index(["method", "seed"], verify_integrity=True).index
    if len(actual) != len(expected) or not expected.isin(actual).all() or not fits.samples.eq(83).all():
        raise ValueError("Expected 83 samples and seeds 0–24 for every reported method")
    if (fits.block.isna().any() or fits.block.nunique() != len(SEEDS)
            or not fits.groupby("seed").block.nunique().eq(1).all()):
        raise ValueError("Expected one distinct, matched node block per seed")
    # The unreported timing control occupied the remaining position in each allocation.
    order = pd.crosstab(fits.method, fits.position)
    if (fits.duplicated(["seed", "position"]).any() or set(order.columns) != set(range(8))
            or not order.isin([3, 4]).all().all() or not (25 - order.sum()).isin([3, 4]).all()):
        raise ValueError("Missing or unbalanced within-block position")
    views = fits[["r2_" + v for v in ORGANS]]
    if (not np.isfinite(fits[METRICS]).all().all() or not np.isfinite(views).all().all()
            or not np.allclose(fits.r2, views.mean(axis=1), rtol=0, atol=1e-12)
            or not fits[["wall_s", "peak_rss_mib"]].gt(0).all().all()
            or not fits.k.between(1, 30).all() or not fits.k.mod(1).eq(0).all()):
        raise ValueError("Invalid timings, dimensions or five-organ reconstruction scores")
    cling = fits[fits.method == "cling"]
    if (not cling.reason.isin(["three_blocks", "early_exit", "qualified_at_cap"]).all()
            or not cling.sweeps.between(4000, 48000).all() or not cling.sweeps.mod(2000).eq(0).all()
            or not np.isfinite(cling.final_elbo).all()):
        raise ValueError("One or more CLING fits failed the stopping checks")
    for width in (16, round(cling.k.mean())):
        method = f"multigrate-{width}"
        if method not in METHODS or not fits.loc[fits.method == method, "k"].eq(width).all():
            raise ValueError("Multigrate width does not match the reported configuration")
    if round(cling.k.mean()) != 25:
        raise ValueError("The reported matched width no longer equals the rounded CLING mean")
    return fits


def paired_ratios(directory=HERE):
    """Median of comparator time divided by CLING time within each seed block."""
    times = seed_rows(directory).pivot(index="block", columns="method", values="wall_s")
    return times.drop(columns="cling").div(times.cling, axis=0).median().to_dict()


def diagnostics(directory=HERE):
    fits = seed_rows(directory)
    rows = []
    for method in METHODS:
        by_seed = fits[fits.method == method].sort_values("seed")
        row = dict(method=method, fits=len(by_seed))
        for metric in METRICS:
            x = by_seed[metric]
            row[metric + "_n"] = len(x)
            row[metric + "_mean"] = x.mean()
            row[metric + "_sd"] = x.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    folder = parser.parse_args().directory
    diagnostics(folder).to_csv(folder / "fit-diagnostics-summary.csv", index=False)
    print("Median paired fit-time ratios relative to CLING", paired_ratios(folder))
