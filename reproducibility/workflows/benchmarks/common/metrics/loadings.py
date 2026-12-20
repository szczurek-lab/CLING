"""Feature support recovery on matched factor–view pairs at the planted sparsity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .recovery import factor_recovery_hungarian


@dataclass(frozen=True)
class SupportScores:
    """P / R / F1 / Jaccard for one (factor, view) cell."""

    precision: float
    recall: float
    f1: float
    jaccard: float


def _scores(true_supp: np.ndarray, est_supp: np.ndarray) -> SupportScores:
    tp = int(np.logical_and(true_supp, est_supp).sum())
    fp = int(np.logical_and(~true_supp, est_supp).sum())
    fn = int(np.logical_and(true_supp, ~est_supp).sum())
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    j = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return SupportScores(precision=p, recall=r, f1=f1, jaccard=j)


def binarise_to_planted_sparsity(W_est_col: np.ndarray, sparsity: float) -> np.ndarray:
    """Threshold ``|W_est_col|`` so the active fraction matches ``1 - sparsity``.

    ``sparsity`` is the *planted* sparsity (e.g. ``0.8`` => 20% active).
    The threshold is the ``sparsity``-th quantile of ``|W_est_col|``.
    """
    if W_est_col.size == 0:
        return np.zeros(0, dtype=bool)
    thresh = np.quantile(np.abs(W_est_col), sparsity)
    return np.abs(W_est_col) > thresh


def loading_support_metrics(
    W_true: List[np.ndarray],
    support_masks_true: List[np.ndarray],
    W_est: List[np.ndarray],
    Z_true: np.ndarray,
    Z_est: np.ndarray,
    sparsity: float,
) -> Dict[str, float]:
    """Aggregate P / R / F1 / Jaccard across matched (k, m) pairs.

    Returns four scalars (means across pairs) and the per-pair tables
    so the figure code can compute per-view breakdowns if desired.
    """
    K_true = Z_true.shape[1]
    K_est = Z_est.shape[1]
    if K_true == 0 or K_est == 0:
        return dict(precision=0.0, recall=0.0, f1=0.0, jaccard=0.0)

    _, pairs = factor_recovery_hungarian(Z_true, Z_est)

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    jaccards: List[float] = []

    for k_t, k_e in pairs:
        for m in range(len(W_true)):
            true_supp = support_masks_true[m][:, int(k_t)].astype(bool)
            # Skip (factor, view) cells with no planted support. Simulators with
            # view-factor activity (e.g. mofa_generative) leave an EMPTY true
            # column for inactive pairs -- there is no recoverable signal there.
            # Since the estimated support is always forced non-empty by the
            # quantile threshold, scoring such a cell yields a constant 0 for
            # EVERY method, compressing the panel and masking real differences.
            # This guard is a no-op for full-support simulators (e.g.
            # linear_sparse), whose support columns are never empty.
            if not true_supp.any():
                continue
            est_supp = binarise_to_planted_sparsity(
                W_est[m][:, int(k_e)], sparsity=sparsity
            )
            s = _scores(true_supp, est_supp)
            precisions.append(s.precision)
            recalls.append(s.recall)
            f1s.append(s.f1)
            jaccards.append(s.jaccard)

    return dict(
        precision=float(np.mean(precisions)) if precisions else 0.0,
        recall=float(np.mean(recalls)) if recalls else 0.0,
        f1=float(np.mean(f1s)) if f1s else 0.0,
        jaccard=float(np.mean(jaccards)) if jaccards else 0.0,
    )
