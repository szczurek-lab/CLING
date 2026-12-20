"""Reproduce the seed 6 GBM expression-program comparison using factor-pair summaries.

The correlation uses factor scores. Each absolute cosine uses the two loading
vectors in a single view. Patient scores are unnecessary for this check.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper import GBM_SUMMARY  # noqa: E402


def main():
    pairs = pd.read_csv(GBM_SUMMARY / "catalog" / "all_factor_pairs.csv").set_index(
        ["factor_a", "factor_b"], verify_integrity=True)
    if set(pairs.index) != {(a, b) for a in range(1, 28) for b in range(a + 1, 28)}:
        raise ValueError("Expected 351 distinct factor pairs")
    pair = pairs.loc[(6, 8)]
    values = (pair.r, abs(pair.expression_cos), abs(pair.methylation_cos))
    printed = tuple(f"{v:.3f}" for v in values)
    print("Score r, expression |cosine|, methylation |cosine|:", *printed)
    if not np.isfinite(values).all() or printed != ("-0.054", "0.058", "0.023"):
        raise ValueError("Mismatch in the representative fit for factors 6 and 8")
    top = pairs.r.abs()
    if top.idxmax() != (5, 9) or f"{top.max():.3f}" != "0.454" or (top > .30).sum() != 7:
        raise ValueError("GBM maximum and frequency of absolute score correlations differ")


if __name__ == "__main__":
    main()
