"""Linear sparse multi-view factor simulator.

Implements the data-generating process of the main simulation figures
(Appendix B).

Generative model
----------------
For each view ``m = 0, ..., M-1`` and each ``(n, d, k)``::

    Z[n, k]             ~ N(0, 1)
    alpha[m][d, k]      ~ Gamma(shape=a_alpha, rate=b_alpha)
    mask[m][d, k]       ~ Bernoulli(1 - sparsity)
    eps_W[m][d, k]      ~ N(0, 1)
    W[m][d, k]          = mask[m][d, k] * eps_W[m][d, k] / sqrt(alpha[m][d, k])
    tau[m][d]           = 1 / noise_std**2     if noise_std is given
                          ~ Gamma(a_tau, b_tau) otherwise
    Y[m][n, d]          ~ N((Z @ W[m].T)[n, d], 1 / tau[m][d])

By design this is *not* CLING's own generative process: there is no
cumulative shrinkage ``gamma_k^m`` (implicitly set to 1 across factors),
and sparsity is induced by an element-wise Bernoulli mask rather than
the Gamma--Gamma local precision hierarchy that CLING fits. The point
is to evaluate CLING under a misspecified generator.

Implementation notes
--------------------
1. Every draw, including the Bernoulli mask, uses the seeded
   :class:`numpy.random.Generator`, so results are exactly reproducible.
2. The Bernoulli support mask is returned as ``support_masks`` so that
   loading-recovery metrics can compute precision / recall / F1 against
   the *true* support, not only a quantile-binarised estimate.
3. The return value is a frozen :class:`LinearSparseSim` dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class LinearSparseSim:
    """Result bundle from :func:`simulate_linear_sparse`.

    Attributes
    ----------
    data
        Per-view data matrices, keyed ``"M0"``, ``"M1"``, ..., each with
        shape ``(N, D_m)``.
    Z
        Latent score matrix, shape ``(N, K)``.
    W
        Per-view loading matrices, each with shape ``(D_m, K)``.
    support_masks
        Per-view boolean Bernoulli masks, each with shape ``(D_m, K)``.
        ``True`` marks loadings that are non-zero in the ground truth;
        consumed by the loading-recovery (P / R / F1 / Jaccard) metrics.
    alphas
        Per-view local-precision matrices, each with shape ``(D_m, K)``.
    taus
        Per-view noise precisions, length ``D_m``.
    means
        Per-view noise-free signal ``Z @ W^T``, shape ``(N, D_m)``.
    config
        Configuration dict that produced this simulation. Round-tripped
        from / to the YAML sweep configs; useful for provenance.
    """

    data: Dict[str, np.ndarray]
    Z: np.ndarray
    W: List[np.ndarray]
    support_masks: List[np.ndarray]
    alphas: List[np.ndarray]
    taus: List[np.ndarray]
    means: List[np.ndarray]
    config: Dict


def simulate_linear_sparse(
    *,
    N: int,
    K: int,
    D: Union[int, Sequence[int]],
    M: Optional[int] = None,
    sparsity: float = 0.8,
    noise_std: Optional[float] = 1.0,
    a_alpha: float = 1.0,
    b_alpha: float = 1.0,
    a_tau: float = 1.0,
    b_tau: float = 1.0,
    center: bool = False,
    mcar_missing_frac: float = 0.0,
    mcar_whole_view_frac: float = 0.0,
    seed: int = 0,
) -> LinearSparseSim:
    """Sample multi-view Gaussian data under a sparse linear factor model.

    All inputs are keyword-only to keep call sites self-documenting.

    Parameters
    ----------
    N
        Number of samples (rows of every view).
    K
        True latent dimensionality.
    D
        Feature counts. Either an :class:`int` (broadcast to all views)
        or a length-``M`` sequence.
    M
        Number of views. Inferred from ``D`` when ``D`` is a sequence.
    sparsity
        Fraction of loadings forced to zero. ``0.8`` means 80% of
        ``(d, k)`` entries have a zero loading on each view.
    noise_std
        If provided, every noise precision ``tau[m][d]`` is fixed to
        ``1 / noise_std**2``. If ``None``, ``tau`` is sampled from
        ``Gamma(a_tau, b_tau)`` per feature per view.
    a_alpha, b_alpha
        Gamma shape and rate for the local precision ``alpha``.
    a_tau, b_tau
        Gamma shape and rate for the per-feature noise precision
        (used only when ``noise_std is None``).
    center
        Subtract the per-feature column mean of each view before
        returning.
    mcar_missing_frac
        Fraction of individual cells per view replaced with ``NaN``.
    mcar_whole_view_frac
        Fraction of *rows* (samples) per view replaced with ``NaN``.
    seed
        Seed for the :class:`numpy.random.Generator`.

    Returns
    -------
    LinearSparseSim
        Frozen dataclass bundling data, ground truth, and config.
    """

    if N <= 0 or K <= 0:
        raise ValueError("N and K must be positive integers.")
    for name, val in {
        "a_alpha": a_alpha,
        "b_alpha": b_alpha,
        "a_tau": a_tau,
        "b_tau": b_tau,
    }.items():
        if val <= 0:
            raise ValueError(f"{name} must be > 0.")
    if noise_std is not None and noise_std <= 0:
        raise ValueError("noise_std must be > 0 when provided.")
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must lie in [0, 1).")
    if not 0.0 <= mcar_missing_frac <= 1.0:
        raise ValueError("mcar_missing_frac must lie in [0, 1].")
    if not 0.0 <= mcar_whole_view_frac <= 1.0:
        raise ValueError("mcar_whole_view_frac must lie in [0, 1].")

    # Normalise D / M.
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

    rng = np.random.default_rng(seed)

    # Latent scores Z ~ N(0, I).
    Z = rng.standard_normal((N, K))

    W_list: List[np.ndarray] = []
    support_masks: List[np.ndarray] = []
    alphas: List[np.ndarray] = []
    taus: List[np.ndarray] = []
    means: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []

    for m in range(M):
        Dm = D_list[m]

        # Local precision alpha^m_{d, k}.
        alpha = np.maximum(
            rng.gamma(shape=a_alpha, scale=1.0 / b_alpha, size=(Dm, K)),
            _EPS,
        )

        # Sparsity mask and loadings W^m_{d, k} = mask * eps / sqrt(alpha).
        # NOTE: the mask is drawn from the *seeded* rng. The original
        # `sparsity_data` used np.random.rand, leaking the global state.
        eps_W = rng.standard_normal((Dm, K))
        support = rng.random((Dm, K)) > sparsity
        Wm = (eps_W / np.sqrt(np.maximum(alpha, _EPS))) * support

        # Noise-free signal Z W^T.
        Fm = Z @ Wm.T

        # Noise precisions tau^m_d.
        if noise_std is None:
            tau_m = np.maximum(
                rng.gamma(shape=a_tau, scale=1.0 / b_tau, size=Dm),
                _EPS,
            )
        else:
            tau_m = np.full(Dm, 1.0 / float(noise_std) ** 2, dtype=float)

        # Sample Y = F + noise.
        noise = rng.standard_normal((N, Dm)) / np.sqrt(tau_m[np.newaxis, :])
        Ym = Fm + noise
        if center:
            Ym = Ym - Ym.mean(axis=0, keepdims=True)

        W_list.append(Wm)
        support_masks.append(support)
        alphas.append(alpha)
        taus.append(tau_m)
        means.append(Fm)
        Y_list.append(Ym)

    # MCAR missingness — per-cell.
    if mcar_missing_frac > 0.0:
        for m in range(M):
            n_cells = N * D_list[m]
            n_drop = int(round(mcar_missing_frac * n_cells))
            if n_drop > 0:
                idx = rng.choice(n_cells, size=n_drop, replace=False)
                flat = Y_list[m].reshape(-1).copy()
                flat[idx] = np.nan
                Y_list[m] = flat.reshape(Y_list[m].shape)

    # MCAR missingness — whole-row (entire view missing for a sample).
    if mcar_whole_view_frac > 0.0:
        for m in range(M):
            n_drop = int(round(mcar_whole_view_frac * N))
            if n_drop > 0:
                rows = rng.choice(N, size=n_drop, replace=False)
                Ym = Y_list[m].copy()
                Ym[rows, :] = np.nan
                Y_list[m] = Ym

    data = {f"M{m}": Y_list[m] for m in range(M)}

    config = dict(
        N=N,
        K=K,
        D=D_list,
        M=M,
        sparsity=sparsity,
        noise_std=noise_std,
        a_alpha=a_alpha,
        b_alpha=b_alpha,
        a_tau=a_tau,
        b_tau=b_tau,
        center=center,
        mcar_missing_frac=mcar_missing_frac,
        mcar_whole_view_frac=mcar_whole_view_frac,
        seed=seed,
    )

    return LinearSparseSim(
        data=data,
        Z=Z,
        W=W_list,
        support_masks=support_masks,
        alphas=alphas,
        taus=taus,
        means=means,
        config=config,
    )
