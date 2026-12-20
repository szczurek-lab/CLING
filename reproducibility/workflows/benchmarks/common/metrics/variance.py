"""Per-view and pooled variance explained on centred features."""

from __future__ import annotations

from typing import List

import numpy as np


def _ss_total_centered(Y: np.ndarray) -> float:
    """Total sum of squares of ``Y`` after per-feature centering."""
    centered = Y - np.nanmean(Y, axis=0, keepdims=True)
    return float(np.nansum(centered ** 2))


def explained_variance_per_view(
    views: List[np.ndarray],
    Z: np.ndarray,
    W: List[np.ndarray],
) -> np.ndarray:
    """R² of the full ``Z W^T`` reconstruction, per view. Shape ``(M,)``."""
    M = len(views)
    out = np.zeros(M)
    for m in range(M):
        Y = views[m]
        Y_hat = Z @ W[m].T
        ss_resid = float(np.nansum((Y - Y_hat) ** 2))
        ss_tot = _ss_total_centered(Y)
        out[m] = 1.0 - ss_resid / ss_tot if ss_tot > 0 else float("nan")
    return out


def explained_variance_per_factor_view(
    views: List[np.ndarray],
    Z: np.ndarray,
    W: List[np.ndarray],
) -> np.ndarray:
    """R² of the rank-1 reconstruction by each factor, per view.

    Shape ``(K, M)``. Entry ``[k, m]`` is the R² of ``z_k w^m_k`` against
    view ``m``; this matches the per-factor variance-explained
    convention used by ``external_models_utils.explained_variance_factor_view``
    in the legacy harness and what CLING's pruning rule consumes.
    """
    K = Z.shape[1]
    M = len(views)
    out = np.zeros((K, M))
    for m in range(M):
        Y = views[m]
        ss_tot = _ss_total_centered(Y)
        if ss_tot <= 0:
            out[:, m] = float("nan")
            continue
        for k in range(K):
            pred_k = np.outer(Z[:, k], W[m][:, k])
            ss_resid_k = float(np.nansum((Y - pred_k) ** 2))
            out[k, m] = 1.0 - ss_resid_k / ss_tot
    return out


def explained_variance_per_factor(
    views: List[np.ndarray],
    Z: np.ndarray,
    W: List[np.ndarray],
) -> np.ndarray:
    """Average R² of each factor across views. Shape ``(K,)``."""
    return np.nanmean(explained_variance_per_factor_view(views, Z, W), axis=1)


def explained_variance_total(
    views: List[np.ndarray],
    Z: np.ndarray,
    W: List[np.ndarray],
) -> float:
    """R² pooled across all views and features. Scalar."""
    ss_resid = 0.0
    ss_tot = 0.0
    for m in range(len(views)):
        Y = views[m]
        Y_hat = Z @ W[m].T
        ss_resid += float(np.nansum((Y - Y_hat) ** 2))
        ss_tot += _ss_total_centered(Y)
    return 1.0 - ss_resid / ss_tot if ss_tot > 0 else float("nan")
