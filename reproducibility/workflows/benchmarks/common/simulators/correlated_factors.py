"""Generate Gaussian factors with AR(1) correlation and standardised signals."""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np

from .linear_sparse import LinearSparseSim, simulate_linear_sparse

_EPS = 1e-12
_VALID_STRUCTURES = ("ar1", "equicorrelation")


def _correlation_matrix(K: int, rho: float, structure: str) -> np.ndarray:
    """Population K x K correlation matrix ``R(rho)`` (unit diagonal).

    ``"ar1"``            -> ``R[i, j] = rho ** |i - j|``.
    ``"equicorrelation"`` -> ``R = (1 - rho) I + rho J``.

    Both equal the identity at ``rho = 0``. Validity (positive-definiteness)
    for the supported ``rho >= 0`` range is documented in the module
    docstring; the Cholesky in the caller will raise if a pathological
    ``(rho, structure)`` ever slips through.
    """
    if structure == "ar1":
        idx = np.arange(K)
        exponent = np.abs(idx[:, None] - idx[None, :])
        return rho ** exponent.astype(float)
    if structure == "equicorrelation":
        R = np.full((K, K), float(rho))
        np.fill_diagonal(R, 1.0)
        return R
    raise ValueError(
        f"corr_structure must be one of {_VALID_STRUCTURES}, got {structure!r}."
    )


def _theoretical_mean_abs_offdiag(K: int, rho: float, structure: str) -> float:
    """ theoretical mean abs offdiag."""

    if K < 2:
        return 0.0
    if structure == "equicorrelation":
        return float(rho)
    if structure == "ar1":
        gaps = np.arange(1, K)
        counts = (K - gaps).astype(float)          # # of pairs at lag g
        total = float(np.sum(counts * (rho ** gaps.astype(float))))
        n_offdiag = K * (K - 1) / 2.0              # upper-triangle pair count
        return total / n_offdiag
    raise ValueError(
        f"corr_structure must be one of {_VALID_STRUCTURES}, got {structure!r}."
    )


def _standardise_columns(X: np.ndarray) -> np.ndarray:
    """Per-column standardisation: each column gets mean 0, variance 1.

    Constant (zero-variance) columns are returned as zeros rather than
    amplified to floating-point noise. Identical helper to the one in
    ``heavy_tailed_t`` so the simulators
    standardise the signal the same way. Used here both on the correlated
    latent ``Z`` (so each factor keeps unit scale) and on the per-feature
    noiseless signal (so the rho sweep isolates correlation from SNR).
    """
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    active = std > _EPS
    safe_std = np.where(active, std, 1.0)
    standardised = (X - mean) / safe_std
    return np.where(active, standardised, 0.0)


def _empirical_mean_abs_offdiag(Z: np.ndarray) -> float:
    """Mean absolute off-diagonal of the empirical Pearson corr of ``Z``.

    ``Z`` is ``(N, K)``. Returns 0.0 when ``K < 2``. Columns with zero
    variance (degenerate, should not occur for the correlated latent) are
    treated as uncorrelated (their correlation row/col is set to 0 off the
    diagonal) so the statistic stays well defined.
    """
    K = Z.shape[1]
    if K < 2:
        return 0.0
    Zc = Z - Z.mean(axis=0, keepdims=True)
    sd = np.sqrt((Zc ** 2).mean(axis=0))
    active = sd > _EPS
    safe_sd = np.where(active, sd, 1.0)
    Zn = Zc / safe_sd[None, :]
    corr = (Zn.T @ Zn) / Z.shape[0]
    # Zero out rows/cols of any degenerate column so they read as uncorrelated.
    if not np.all(active):
        corr[~active, :] = 0.0
        corr[:, ~active] = 0.0
    offdiag = corr[~np.eye(K, dtype=bool)]
    return float(np.mean(np.abs(offdiag)))


def simulate_correlated_factors(
    *,
    N: int,
    K: int,
    D: Union[int, Sequence[int]],
    rho: float,
    M: Optional[int] = None,
    corr_structure: str = "ar1",
    sparsity: float = 0.75,
    noise_std: float = 1.0,
    a_alpha: float = 1.0,
    b_alpha: float = 1.0,
    a_tau: float = 1.0,
    b_tau: float = 1.0,
    center: bool = False,
    seed: int = 0,
) -> LinearSparseSim:
    """Generate one T2.3 correlated-latent-factors dataset.

    See the module docstring for the generative model and rationale.

    Parameters
    ----------
    N, K, D, M, sparsity, a_alpha, b_alpha, a_tau, b_tau, center, seed
        Forwarded to :func:`simulate_linear_sparse` to produce the Tier 1
        latent structure (white ``Z0``, loadings ``W``, sparse supports)
        deterministically from ``seed``. The white ``Z0`` is correlated
        below; the noisy ``Y`` returned by the inner simulator is discarded
        and re-generated after the (identity) observation map.
    rho
        Correlation strength, the sweep coordinate, in ``[0, 1)``. ``rho = 0``
        recovers the independent-factor baseline (``R = I``). Larger ``rho``
        => more strongly correlated factors; see ``factor_corr_offdiag`` in
        the returned ``config`` for the realised correlation.
    corr_structure
        ``"ar1"`` (default; ``R[i,j] = rho**|i-j|``) or ``"equicorrelation"``
        (``R = (1-rho) I + rho J``). Both equal ``I`` at ``rho = 0``.
    noise_std
        Standard deviation of the Gaussian noise added after standardising
        the noiseless signal. The same value is used at every ``rho`` so the
        sweep isolates latent correlation from SNR.

    Returns
    -------
    LinearSparseSim
        Compatible with the Tier 1 / Tier 2 runner and metrics pipeline:

        * ``data``: noisy observed views (active features ~ unit-variance
          signal plus Gaussian noise; inactive features pure noise).
        * ``Z``: the *correlated, standardised* latent scores ``Z_std`` — the
          recovery target (what each method estimates up to rotation /
          permutation). NOTE this differs from the inner simulator's white
          ``Z0``; the ground-truth factor-recovery metric is scored against
          this correlated ``Z``.
        * ``W``, ``support_masks``, ``alphas``, ``taus``: identical to the
          underlying Tier 1 simulator's output, and identical across the rho
          sweep at a fixed seed.
        * ``means``: the standardised noiseless linear signal ``mu_std`` (the
          signal-recovery target). Inactive features are zero by construction.
        * ``config``: extended with the T2.3 provenance keys listed in the
          module docstring.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1).")
    if corr_structure not in _VALID_STRUCTURES:
        raise ValueError(
            f"corr_structure must be one of {_VALID_STRUCTURES}, "
            f"got {corr_structure!r}."
        )
    if noise_std <= 0:
        raise ValueError("noise_std must be > 0.")

    # 0) Latent structure (validation of N, K, D, M, sparsity and the Gamma
    # priors happens inside simulate_linear_sparse). The white Z0 is taken
    # as the base latent; the noisy Y and means are discarded and re-built.
    base = simulate_linear_sparse(
        N=N, K=K, D=D, M=M,
        sparsity=sparsity,
        noise_std=1.0,                     # discarded; we re-add noise below
        a_alpha=a_alpha, b_alpha=b_alpha,
        a_tau=a_tau, b_tau=b_tau,
        center=False,                      # we handle centering here
        mcar_missing_frac=0.0,
        mcar_whole_view_frac=0.0,
        seed=seed,
    )
    K_true = int(base.config["K"])

    # 1) Correlate the latent factors. At rho = 0 R = I and L = I, so
    # Z_corr == Z0 exactly (np.linalg.cholesky(I) == I to machine precision).
    R = _correlation_matrix(K_true, float(rho), corr_structure)
    L = np.linalg.cholesky(R)              # lower-triangular, L L^T = R
    Z_corr = base.Z @ L.T                  # rows ~ N(0, R)

    # 2) Re-standardise each latent column to unit sample variance, pinning
    # the per-factor signal scale (isolates correlation from per-factor SNR).
    Z_std = _standardise_columns(Z_corr)

    # Data-level diagnostic: realised vs target mean |off-diagonal| corr.
    emp_offdiag = _empirical_mean_abs_offdiag(Z_std)
    theo_offdiag = _theoretical_mean_abs_offdiag(K_true, float(rho), corr_structure)

    # Separate RNG for the additive noise, keyed on (seed, rho) so the noise
    # pattern is reproducible per cell while different rho at the same seed
    # get fresh, independent draws. round(rho*1e4) maps the default grid
    # (0, 0.2, 0.4, 0.6, 0.8, 0.95) to distinct integers 0, 2000, ..., 9500.
    noise_seed_seq = np.random.SeedSequence(
        (int(seed), int(round(float(rho) * 10_000)))
    )
    noise_rng = np.random.default_rng(noise_seed_seq)

    Y_views: List[np.ndarray] = []
    mu_std_views: List[np.ndarray] = []
    sd_eta_per_view: List[float] = []

    for Wm in base.W:
        # 3) Linear signal from the *correlated* latent.
        eta = Z_std @ Wm.T

        # 4) Global per-view rescaling (single scalar — preserves the
        # per-feature signal heterogeneity inherited from W).
        sd_eta = float(np.std(eta))
        eta_tilde = eta / max(sd_eta, _EPS)

        # Apply the linear observation map.
        mu = eta_tilde

        # 6) Standardise the noiseless signal per feature so the sweep
        # isolates the latent correlation from SNR. Inactive features -> 0.
        mu_std = _standardise_columns(mu)

        # 7) Add rho-independent Gaussian noise.
        noise = noise_rng.standard_normal(mu_std.shape) * float(noise_std)
        Y = mu_std + noise
        if center:
            Y = Y - Y.mean(axis=0, keepdims=True)

        Y_views.append(Y)
        mu_std_views.append(mu_std)
        sd_eta_per_view.append(sd_eta)

    data = {f"M{m}": Y_views[m] for m in range(len(Y_views))}
    config = dict(base.config)
    config.update(
        rho=float(rho),
        corr_structure=str(corr_structure),
        noise_std=float(noise_std),
        factor_corr_offdiag=float(emp_offdiag),
        factor_corr_offdiag_theoretical=float(theo_offdiag),
        eta_tilde_sd_per_view=sd_eta_per_view,
        simulator="correlated_factors",
    )

    return LinearSparseSim(
        data=data,
        Z=Z_std,                           # correlated latent = recovery target
        W=base.W,
        support_masks=base.support_masks,
        alphas=base.alphas,
        taus=base.taus,
        means=mu_std_views,                # noiseless signal target
        config=config,
    )
