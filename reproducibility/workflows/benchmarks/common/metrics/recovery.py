"""One-to-one matching of planted and estimated factors by absolute Spearman correlation."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr


def k_error(K_true: int, K_eff: int) -> int:
    """Signed difference ``K_eff - K_true``."""
    return int(K_eff) - int(K_true)


def absolute_spearman_matrix(Z_true: np.ndarray, Z_est: np.ndarray) -> np.ndarray:
    """``|Spearman|`` of every (true, estimated) factor pair.

    Shape ``(K_true, K_est)``. Diagonal-aligned 1.0 if the estimate
    perfectly recovers the truth (up to permutation and sign).
    """
    K_true = Z_true.shape[1]
    K_est = Z_est.shape[1]
    out = np.zeros((K_true, K_est))
    for i in range(K_true):
        for j in range(K_est):
            corr, _ = spearmanr(Z_true[:, i], Z_est[:, j])
            out[i, j] = abs(corr) if np.isfinite(corr) else 0.0
    return out


def factor_recovery_hungarian(
    Z_true: np.ndarray, Z_est: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Mean absolute Spearman correlation under a one-to-one match.

    Returns
    -------
    score
        Mean ``|Spearman|`` across matched (true, estimated) factor pairs.
        Averaged over ``min(K_true, K_est)`` pairs.
    matched_pairs
        Array of shape ``(min(K_true, K_est), 2)``; column 0 are the
        true-factor indices, column 1 are the estimated-factor indices.
    """
    K_true = Z_true.shape[1]
    K_est = Z_est.shape[1]
    if K_true == 0 or K_est == 0:
        return 0.0, np.empty((0, 2), dtype=int)

    sim = absolute_spearman_matrix(Z_true, Z_est)
    cost = 1.0 - sim                                          # minimise (1 - |corr|)
    row_ind, col_ind = linear_sum_assignment(cost)
    matched = sim[row_ind, col_ind]
    pairs = np.stack([row_ind, col_ind], axis=1)
    return float(np.mean(matched)), pairs


def factor_recovery_greedy(Z_true: np.ndarray, Z_est: np.ndarray) -> float:
    """Legacy per-true-factor max-correlation rule.

    For each true factor, take its best ``|Spearman|`` against any
    estimated factor (estimated factors may be reused). Average over
    true factors.
    """
    K_true = Z_true.shape[1]
    if K_true == 0 or Z_est.shape[1] == 0:
        return 0.0
    sim = absolute_spearman_matrix(Z_true, Z_est)
    return float(np.mean(sim.max(axis=1)))
