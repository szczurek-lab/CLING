"""Generate a controlled spread of log signal-to-noise ratios."""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np

from .linear_sparse import LinearSparseSim, simulate_linear_sparse

_EPS = 1e-12

_VALID_STRUCTURES = ("per_view", "per_feature")
# Per-structure code folded into the noise SeedSequence so the two structures
# draw independent noise even at a matched (seed, snr_log_spread).
_STRUCTURE_CODE = {"per_view": 0, "per_feature": 1}


def _symmetric_unit_std_coords(n: int) -> np.ndarray:
    """``n`` evenly spaced symmetric points with mean 0 and population std 1.

    Returns ``[0.0]`` for ``n == 1`` (a single unit carries no spread, so its
    log-SNR offset is zero and ``sigma = noise_std``). For ``n >= 2`` the points
    are ``linspace(-1, 1, n)`` rescaled to unit standard deviation, so
    ``snr_log_spread`` multiplied by these coordinates has standard deviation
    exactly ``snr_log_spread``.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if n == 1:
        return np.array([0.0])
    pts = np.linspace(-1.0, 1.0, n)
    pts = pts - pts.mean()
    std = pts.std()  # population std (ddof=0)
    return pts / max(std, _EPS)


def _standardise_columns(X: np.ndarray) -> np.ndarray:
    """Per-feature standardisation: each column gets mean 0, variance 1.

    Constant (zero-variance) columns are returned as zeros rather than
    amplified to floating-point noise -- these are inactive features (all-zero
    loading vector, probability ``sparsity ** K``) with no signal to
    standardise. Identical to the helper in ``heavy_tailed_t``.
    """
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    active = std > _EPS
    safe_std = np.where(active, std, 1.0)
    standardised = (X - mean) / safe_std
    return np.where(active, standardised, 0.0)


def simulate_heteroscedastic(
    *,
    N: int,
    K: int,
    D: Union[int, Sequence[int]],
    snr_log_spread: float,
    snr_structure: str = "per_view",
    M: Optional[int] = None,
    sparsity: float = 0.75,
    noise_std: float = 1.0,
    a_alpha: float = 1.0,
    b_alpha: float = 1.0,
    a_tau: float = 1.0,
    b_tau: float = 1.0,
    center: bool = False,
    seed: int = 0,
) -> LinearSparseSim:
    """Generate one T2.4 heterogeneous-SNR dataset.

    See the module docstring for the generative model and rationale.

    Parameters
    ----------
    N, K, D, M, sparsity, a_alpha, b_alpha, a_tau, b_tau, center, seed
        Forwarded to :func:`simulate_linear_sparse` to produce the Tier 1
        latent factor structure (Z, W, support masks) deterministically from
        ``seed``. The noisy Y returned by the inner simulator is discarded --
        we re-add heterogeneous Gaussian noise after the (identity) map.
    snr_log_spread
        The sweep coordinate: the standard deviation of the per-unit log-SNR.
        ``snr_log_spread = 0`` recovers the homogeneous Gaussian baseline
        (every unit gets noise std ``noise_std``). Larger values spread the
        per-unit SNRs further apart about a fixed geometric mean.
    snr_structure
        ``"per_view"`` (default) or ``"per_feature"``; see the module docstring.
    noise_std
        Baseline noise scale ``sigma0``. Sets the (fixed) geometric-mean noise
        level; the geometric-mean SNR is ``1 / noise_std**2`` at every spread.

    Returns
    -------
    LinearSparseSim
        Compatible with the Tier 1 / Tier 2 runner and metrics pipeline:

        * ``data``: noisy observed views (active features ~ unit-variance signal
          plus per-unit Gaussian noise; inactive features pure noise).
        * ``Z``, ``W``, ``support_masks``, ``alphas``, ``taus``: identical to
          the underlying Tier 1 simulator's output, and identical across the
          spread sweep at a fixed seed.
        * ``means``: the standardised noiseless linear signal ``mu_std`` (the
          recovery target). Identical across the sweep at a fixed seed.
        * ``config``: extended with the T2.4 provenance keys listed in the
          module docstring.
    """
    if snr_log_spread < 0:
        raise ValueError("snr_log_spread must be >= 0.")
    if snr_structure not in _VALID_STRUCTURES:
        raise ValueError(
            f"snr_structure must be one of {_VALID_STRUCTURES}; "
            f"got {snr_structure!r}."
        )
    if noise_std <= 0:
        raise ValueError("noise_std must be > 0.")

    # 1) Latent structure (validation of N, K, D, M, sparsity and the Gamma
    # priors happens inside simulate_linear_sparse). The noisy Y and means
    # produced there are discarded; we re-add noise below.
    base = simulate_linear_sparse(
        N=N, K=K, D=D, M=M,
        sparsity=sparsity,
        noise_std=1.0,                     # discarded; we re-add noise
        a_alpha=a_alpha, b_alpha=b_alpha,
        a_tau=a_tau, b_tau=b_tau,
        center=False,                      # we handle centering here
        mcar_missing_frac=0.0,
        mcar_whole_view_frac=0.0,
        seed=seed,
    )

    M_eff = int(base.config["M"])
    D_list = list(base.config["D"])
    spread = float(snr_log_spread)

    # Per-view unit coordinates (used directly for per_view; per_feature builds
    # its own per-view gradients below). u_view[m] sets view m's log-SNR offset.
    u_view = _symmetric_unit_std_coords(M_eff)

    # Separate RNG for the additive noise, keyed on (seed, spread, structure)
    # so the noise is reproducible per cell, different spreads at the same seed
    # get fresh draws, and the two structures never share a noise stream.
    noise_seed_seq = np.random.SeedSequence(
        (int(seed), int(round(spread * 10_000)), _STRUCTURE_CODE[snr_structure])
    )
    noise_rng = np.random.default_rng(noise_seed_seq)

    Y_views: List[np.ndarray] = []
    mu_std_views: List[np.ndarray] = []
    sd_eta_per_view: List[float] = []

    # Intended per-unit SNR bookkeeping (deterministic given spread).
    snr_per_view: List[float] = []                 # per-view SNR (or geo-mean)
    noise_std_per_view: List[float] = []           # per_view only
    all_intended_log_snr: List[np.ndarray] = []    # for snr_min/max/geom-mean

    # Realised (empirical) per-unit log-SNR, from the drawn noise.
    realised_log_snr: List[float] = []

    for m, Wm in enumerate(base.W):
        Dm = D_list[m]

        # 2) Linear signal.
        eta = base.Z @ Wm.T

        # 3) Global per-view rescaling (single scalar, preserves the
        # per-feature signal heterogeneity inherited from W).
        sd_eta = float(np.std(eta))
        eta_tilde = eta / max(sd_eta, _EPS)

        # 4) Identity observation map.
        mu = eta_tilde

        # 5) Standardise the noiseless signal per feature (unit signal variance
        # on active features; inactive -> 0). SNR_i = 1 / sigma_i**2.
        mu_std = _standardise_columns(mu)

        # 6) Per-unit noise std and additive Gaussian noise.
        if snr_structure == "per_view":
            sigma_scalar = noise_std * np.exp(-spread * u_view[m] / 2.0)
            sigma_vec = np.full(Dm, sigma_scalar, dtype=float)
            noise_std_per_view.append(float(sigma_scalar))
            intended_log_snr = np.array([-2.0 * np.log(sigma_scalar)])
            snr_per_view.append(float(np.exp(intended_log_snr[0])))
        else:  # per_feature
            u_feat = _symmetric_unit_std_coords(Dm)
            sigma_vec = noise_std * np.exp(-spread * u_feat / 2.0)
            intended_log_snr = -2.0 * np.log(sigma_vec)
            # Per-view geometric-mean SNR (~1: the within-view gradient is
            # zero-mean in log-SNR).
            snr_per_view.append(float(np.exp(np.mean(intended_log_snr))))

        all_intended_log_snr.append(intended_log_snr)

        noise = noise_rng.standard_normal(mu_std.shape) * sigma_vec[np.newaxis, :]
        Y = mu_std + noise
        if center:
            Y = Y - Y.mean(axis=0, keepdims=True)

        # Realised per-unit log-SNR from the drawn noise (signal var = 1 by
        # construction on active features). per_view: pool the view's noise
        # into one variance estimate. per_feature: per-feature column variance.
        if snr_structure == "per_view":
            noise_var = float(np.var(noise))
            realised_log_snr.append(-float(np.log(max(noise_var, _EPS))))
        else:
            col_var = np.var(noise, axis=0)
            realised_log_snr.extend(
                (-np.log(np.maximum(col_var, _EPS))).tolist()
            )

        Y_views.append(Y)
        mu_std_views.append(mu_std)
        sd_eta_per_view.append(sd_eta)

    intended_log_snr_all = np.concatenate(all_intended_log_snr)
    snr_min = float(np.exp(intended_log_snr_all.min()))
    snr_max = float(np.exp(intended_log_snr_all.max()))
    snr_ratio = float(snr_max / max(snr_min, _EPS))
    geom_mean_snr = float(np.exp(np.mean(intended_log_snr_all)))

    realised = np.asarray(realised_log_snr, dtype=float)
    snr_log_spread_realised = (
        float(np.std(realised)) if realised.size > 1 else 0.0
    )

    data = {f"M{m}": Y_views[m] for m in range(len(Y_views))}
    config = dict(base.config)
    config.update(
        snr_log_spread=float(spread),
        snr_structure=snr_structure,
        noise_std=float(noise_std),
        snr_ratio=snr_ratio,
        snr_min=snr_min,
        snr_max=snr_max,
        geom_mean_snr=geom_mean_snr,
        snr_per_view=[float(s) for s in snr_per_view],
        noise_std_per_view=(
            [float(s) for s in noise_std_per_view]
            if snr_structure == "per_view" else None
        ),
        snr_log_spread_realised=snr_log_spread_realised,
        eta_tilde_sd_per_view=sd_eta_per_view,
        simulator="heteroscedastic",
    )

    return LinearSparseSim(
        data=data,
        Z=base.Z,
        W=base.W,
        support_masks=base.support_masks,
        alphas=base.alphas,
        taus=base.taus,
        means=mu_std_views,                # noiseless signal target
        config=config,
    )
