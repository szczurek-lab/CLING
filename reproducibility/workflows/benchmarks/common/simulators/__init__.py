"""Synthetic data generators for the controlled experiments."""

from .linear_sparse import LinearSparseSim, simulate_linear_sparse
from .mofa_generative import MofaGenerativeSim, simulate_mofa_generative
from .heavy_tailed_t import simulate_heavy_tailed_t
from .correlated_factors import simulate_correlated_factors
from .heteroscedastic import simulate_heteroscedastic

__all__ = [
    "LinearSparseSim",
    "simulate_linear_sparse",
    "MofaGenerativeSim",
    "simulate_mofa_generative",
    "simulate_heavy_tailed_t",
    "simulate_correlated_factors",
    "simulate_heteroscedastic",
]
