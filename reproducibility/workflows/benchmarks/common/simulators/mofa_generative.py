"""Mofa generative."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class MofaGenerativeSim:
    """Result bundle from :func:`simulate_mofa_generative`.

    Same attributes as ``LinearSparseSim`` (data / Z / W / support_masks /
    alphas / taus / means / config) so both flow through the metric pipeline
    identically. ``active`` (per view, length-K boolean: is factor k active in
    this view) is added for provenance / the generator sanity check.
    """

    data: Dict[str, np.ndarray]
    Z: np.ndarray
    W: List[np.ndarray]
    support_masks: List[np.ndarray]
    alphas: List[np.ndarray]
    taus: List[np.ndarray]
    means: List[np.ndarray]
    active: List[np.ndarray]
    config: Dict


def simulate_mofa_generative(
    *,
    N: int,
    K: int,
    D: Union[int, Sequence[int]],
    M: Optional[int] = None,
    sigma: float = 1.0,
    sparsity: float = 0.75,
    center: bool = True,
    seed: int = 0,
    K_pool: Optional[int] = None,
    active_precision: float = 1.0,
    inactive_precision: float = 1000.0,
    view_activity_probability: float = 0.5,
) -> MofaGenerativeSim:
    """Sample single-group, Gaussian, MOFA-style multi-view data.

    Keyword-only. ``D`` is an int (broadcast to ``M`` views) or a length-``M``
    sequence of per-view feature counts. Exactly ``K`` factors are generated
    (``K_true = K``); each is active in >=1 view by construction. ``sigma`` is the
    residual-noise standard-deviation scale; ``sparsity`` is the expected fraction
    of exactly-zero loadings (inclusion probability ``theta = 1 - sparsity``).

    ``K_pool`` (optional, >= K) draws a shared pool of factors and uses the first
    ``K`` -- so a K-sweep run with a common ``K_pool`` nests smaller-K designs
    inside larger ones. Left as ``None`` (== K), factors are drawn fresh per K
    (the K configs do not set it).
    """
    # ---- validation ----
    if N < 1 or K < 1:
        raise ValueError("N and K must be >= 1.")
    if sigma < 0:
        raise ValueError("sigma must be >= 0.")
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must satisfy 0 <= sparsity < 1.")
    if not 0.0 < view_activity_probability <= 1.0:
        raise ValueError("view_activity_probability must satisfy 0 < p <= 1.")
    if active_precision <= 0 or inactive_precision <= 0:
        raise ValueError("precisions must be positive.")

    if isinstance(D, int):
        if M is None:
            raise ValueError("If D is an int, M must be provided.")
        D_list: List[int] = [int(D)] * int(M)
    else:
        D_list = [int(d) for d in D]
        if M is None:
            M = len(D_list)
        elif len(D_list) != M:
            raise ValueError("length of D must equal M.")
    M = int(M)
    K = int(K)
    if any(d < 1 for d in D_list):
        raise ValueError("every feature dimension must be >= 1.")
    if K_pool is None:
        K_pool = K
    K_pool = int(K_pool)
    if K_pool < K:
        raise ValueError("K_pool must be >= K.")

    # ---- independent RNG streams (matched sweeps; see module docstring) ----
    z_seed, activity_seed, weight_seed, noise_seed = np.random.SeedSequence(int(seed)).spawn(4)
    rng_z = np.random.default_rng(z_seed)
    rng_activity = np.random.default_rng(activity_seed)
    rng_weights = np.random.default_rng(weight_seed)
    rng_noise = np.random.default_rng(noise_seed)

    # ---- 1) latent factors Z ~ N(0, 1) ----
    Z = rng_z.normal(0.0, 1.0, size=(N, K_pool))[:, :K].copy()

    # ---- 2) per-view-factor ARD activity; >=1 active view per factor ----
    active_pool = rng_activity.random(size=(M, K_pool)) < view_activity_probability
    for k in range(K_pool):
        if not active_pool[:, k].any():
            active_pool[rng_activity.integers(0, M), k] = True
    alpha_pool = np.where(active_pool, active_precision, inactive_precision).astype(float)

    # ---- 3) spike-and-slab loadings W = S * W_hat, S ~ Bernoulli(1 - sparsity) ----
    W_list: List[np.ndarray] = []
    support_masks: List[np.ndarray] = []
    alphas: List[np.ndarray] = []
    active_list: List[np.ndarray] = []
    for m, D_m in enumerate(D_list):
        slab_std = rng_weights.normal(0.0, 1.0, size=(D_m, K_pool))
        loading_sd = 1.0 / np.sqrt(alpha_pool[m, :])          # (K_pool,)
        slab = slab_std * loading_sd[np.newaxis, :]
        mask = rng_weights.random(size=(D_m, K_pool)) >= sparsity   # nested across sparsity
        W_m = (slab * mask)[:, :K].copy()
        col_active = active_pool[m, :K]
        W_list.append(W_m)
        # True support = spike mask restricted to ACTIVE view-factor pairs.
        support_masks.append((W_m != 0.0) & col_active[np.newaxis, :])
        alphas.append(alpha_pool[m, :K].copy())
        active_list.append(col_active.copy())

    # ---- 4) feature-specific heteroscedastic Gaussian noise; sigma == sd scale ----
    taus: List[np.ndarray] = []
    noise: List[np.ndarray] = []
    for D_m in D_list:
        u = rng_noise.uniform(0.5, 1.5, size=D_m)
        standardized = rng_noise.normal(0.0, 1.0, size=(N, D_m))   # fixed across sigma
        if sigma == 0.0:
            noise.append(np.zeros((N, D_m)))
            taus.append(np.full(D_m, np.inf))
        else:
            var = sigma ** 2 / u
            noise.append(standardized * np.sqrt(var)[np.newaxis, :])
            taus.append(u / sigma ** 2)

    # ---- 5) Gaussian observations Y^m = Z (W^m)^T + E^m ----
    data: Dict[str, np.ndarray] = {}
    means: List[np.ndarray] = []
    for m in range(M):
        mean_m = Z @ W_list[m].T
        Y_m = mean_m + noise[m]
        if center:
            Y_m = Y_m - Y_m.mean(axis=0, keepdims=True)
        means.append(mean_m)
        data[f"M{m}"] = Y_m

    density = float(np.mean([s.mean() for s in support_masks])) if support_masks else 0.0
    config = dict(
        N=N, K=K, D=D_list, M=M,
        sparsity=float(sparsity),          # planted sparsity; metric reads this per column
        theta=float(1.0 - sparsity),
        active_support_density=density,     # realised active-restricted density (provenance)
        sigma=float(sigma),
        seed=int(seed),
        K_pool=K_pool,
        view_activity_probability=float(view_activity_probability),
        active_precision=float(active_precision),
        inactive_precision=float(inactive_precision),
        center=bool(center),
        groups=1, lscales=0.0, sample_cov=None,
        generator="mofa_generative",
        source="reimplementation of mofapy2.simulate.simulate_mofa.simulate_data (gaussian)",
    )
    return MofaGenerativeSim(
        data=data, Z=Z, W=W_list, support_masks=support_masks,
        alphas=alphas, taus=taus, means=means, active=active_list, config=config,
    )
