"""Prior draws for Figure A.2 with illustrative unit half-Cauchy local scales."""

import numpy as np


M, D, K = 2, 15, 30
SEED = 2
RATES = {"strong": 1.0, "mild": 2.5}


def draw(rate, seed=SEED):
    """Use the same random draws in each regime, changing only the global rate."""
    rng = np.random.default_rng(seed)
    gammas, loadings = [], []
    for _ in range(M):
        delta = rng.gamma(3.0, 1.0 / rate, size=K)
        gamma = np.cumprod(delta)
        phi = rng.gamma(0.5, 1.0, size=(D, K))
        alpha = rng.gamma(0.5, 1.0 / phi)
        variance = 1.0 / (gamma[None, :] * alpha)
        gammas.append(gamma)
        loadings.append(rng.normal(0.0, np.sqrt(variance)))
    return np.array(gammas), np.array(loadings)
