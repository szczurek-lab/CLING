"""Shared interface and result type for the benchmark adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class MethodResult:
    """Fit outputs in a common order across views."""

    # ---- factors and loadings ----
    Z: np.ndarray
    W: List[np.ndarray]

    # ---- effective rank ----
    K_eff: int
    K_max: int

    # ---- variance ----
    var_expl_total: float
    var_expl_per_view: np.ndarray              # shape (M,)
    var_expl_per_factor_view: np.ndarray       # shape (K_eff, M)

    # ---- training trace (Optional for non-VI methods) ----
    elbo_history: Optional[np.ndarray] = None
    K_history: Optional[np.ndarray] = None
    n_iterations: Optional[int] = None
    final_elbo: Optional[float] = None
    converged: Optional[bool] = None

    # ---- resource usage (filled in by the runner, not the adapter) ----
    wall_time_s: float = 0.0
    peak_rss_mb: float = 0.0

    # ---- run provenance ----
    method: str = ""
    seed: int = 0
    hparams: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error_type: Optional[str] = None
    error_msg: Optional[str] = None


class MethodAdapter(ABC):
    """Uniform interface across all benchmarked methods."""

    name: str  # short name from methods.yaml

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def fit(
        self,
        data: Dict[str, np.ndarray],
        K_max: int,
        hparams: Dict[str, Any],
        seed: int,
    ) -> MethodResult:
        """Fit a method with the supplied hyperparameters and seed."""
