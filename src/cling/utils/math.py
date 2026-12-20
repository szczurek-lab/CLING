"""Numerical helpers shared across variational nodes."""

from __future__ import annotations

import numpy as np

EPS = 1e-10
R2_EPS = 1e-12

# Kept for compatibility with callers importing the former shape floor.
MIN_GAMMA_SHAPE = 1.0001


def gamma_inverse_moment(shape: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Return E[1/X] for Gamma(shape, rate), infinite for shape <= 1."""
    result = np.full_like(rate, np.inf, dtype=float)
    return np.divide(rate, shape - 1.0, out=result, where=shape > 1.0)


def log_eps(x, eps: float = EPS):
    """Stable logarithm: ``log(max(x, eps))``."""
    return np.log(np.maximum(x, eps))


def clip_positive(x, eps: float = EPS):
    """Clip values to a strictly positive floor."""
    return np.maximum(x, eps)


__all__ = ["EPS", "MIN_GAMMA_SHAPE", "R2_EPS", "gamma_inverse_moment", "log_eps", "clip_positive"]
