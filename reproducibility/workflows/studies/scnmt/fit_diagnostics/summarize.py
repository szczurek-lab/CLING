"""Recompute Table C.8A and matched fit-time ratios from seed-level summaries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LINEAR = ("cling", "mofa", "muvi", "pca")
METHODS = LINEAR + ("mojitoo-official", "multigrate-16", "multigrate-10")
SEEDS = range(25)
MEASURES = ("max_abs_r", "K", "fit_seconds", "peak_mib")


def seed_rows(directory=HERE):
    fits = pd.read_csv(directory / "resources-by-seed.csv", float_precision="round_trip")
    expected = pd.MultiIndex.from_product([METHODS, SEEDS], names=["method", "seed"])
    actual = fits.set_index(["method", "seed"], verify_integrity=True).index
    if len(actual) != len(expected) or not expected.isin(actual).all():
        raise ValueError("Expected 7 methods and seeds 0–24 for every method")
    if (fits.block.isna().any() or fits.block.nunique() != len(SEEDS)
            or not fits.groupby("seed").block.nunique().eq(1).all()):
        raise ValueError("Methods must be paired within distinct seed blocks")
    if not fits.groupby("seed").position.apply(lambda x: sorted(x) == list(range(7))).all():
        raise ValueError("Missing or repeated within-block position")
    if not pd.crosstab(fits.method, fits.position).isin([3, 4]).all().all():
        raise ValueError("Method order is unbalanced")
    if (not np.isfinite(fits[list(MEASURES)]).all().all()
            or not fits[["fit_seconds", "peak_mib", "K"]].gt(0).all().all()
            or not fits.K.mod(1).eq(0).all() or not fits.max_abs_r.between(0, 1).all()):
        raise ValueError("Invalid resource or redundancy measurement")
    return fits


def paired_ratios(directory=HERE):
    """Median of comparator time divided by CLING time within each seed block."""
    times = seed_rows(directory).pivot(index="block", columns="method", values="fit_seconds")
    return times.drop(columns="cling").div(times.cling, axis=0).median().to_dict()


def diagnostics(directory=HERE):
    fits = seed_rows(directory)
    loading = pd.read_csv(directory / "loading-reference.csv", float_precision="round_trip")
    if set(loading.method) != set(LINEAR) or not loading.loading_stability.between(0, 1 + 1e-12).all():
        raise ValueError("Invalid loading stability results")
    results = []
    for method in METHODS:
        group = fits[fits.method == method].set_index("seed").sort_index()
        for metric in MEASURES:
            x = group[metric]
            results.append((method, metric, len(x), x.mean(), x.std(ddof=1), None))
        if method not in LINEAR:
            continue
        if np.isfinite(group.final_elbo).all():
            ref = group.final_elbo.idxmax()  # First seed wins ties.
        elif group.final_elbo.isna().all():
            ref = 0
        else:
            raise ValueError(f"{method}: partial or nonfinite ELBO records")
        other = loading[loading.method == method].set_index("other_seed", verify_integrity=True).sort_index()
        if not other.index.equals(group.index.drop(ref)) or not other.reference_seed.eq(ref).all():
            raise ValueError(f"{method}: incorrect loading reference or missing comparisons")
        if not other.n_matches.eq(group.K.drop(ref).clip(upper=group.K.loc[ref])).all():
            raise ValueError(f"{method}: incomplete loading matches")
        x = other.loading_stability
        results.append((method, "loading_stability", len(x), x.mean(), x.std(ddof=1), ref))
    return pd.DataFrame(results, columns=["method", "metric", "n", "mean", "sd", "reference_seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    args = parser.parse_args()
    print(diagnostics(args.directory).to_string(index=False))
    print("Median paired fit-time ratios relative to CLING", paired_ratios(args.directory))
