"""Generate heavy-tailed noise with a matched variance or interquartile range."""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np

from .linear_sparse import LinearSparseSim, simulate_linear_sparse

_EPS = 1e-12
# Threshold (in baseline sigma) defining an "outlier" for outlier_rate.
_OUTLIER_SIGMA = 3.0
# Half the inter-quartile range of N(0, 1), i.e. norm.ppf(0.75). Hard-
# coded so the common code path stays numpy-only at import time (the
# T2.2 simulator is likewise numpy-only); scipy is only touched lazily
# for the non-Cauchy nu <= 2 IQR case, which is not in the default grid.
_NORM_IQR_HALF = 0.6744897501960817


def _nu_from_inv_nu(inv_nu: float) -> float:
    """Degrees of freedom ``nu = 1 / inv_nu`` (``inf`` at ``inv_nu = 0``)."""
    if inv_nu <= _EPS:
        return float("inf")
    return 1.0 / float(inv_nu)


def _student_t_upper_quartile(nu: float) -> float:
    """0.75-quantile of the *standard* Student-t_nu (its half-IQR).

    Closed-form for the Cauchy case (``nu = 1`` => ``tan(pi/4) = 1``),
    which is the only ``nu <= 2`` point in the default grid. For any
    other ``nu <= 2`` we defer to scipy lazily so this module needs only
    numpy at import time.
    """
    if abs(nu - 1.0) < _EPS:
        return 1.0
    from scipy import stats  # lazy: only the rare non-Cauchy nu<=2 path
    return float(stats.t.ppf(0.75, nu))


def _noise_params(inv_nu: float, noise_std: float):
    """Return ``(nu, scale, mode)`` for the additive noise at ``inv_nu``.

    ``scale`` multiplies a *standard* draw (standard normal at
    ``inv_nu = 0``, standard Student-t_nu otherwise) so the noise spread
    matches the Gaussian baseline ``N(0, noise_std**2)``; ``mode`` is one
    of ``"gaussian"``, ``"variance"`` (variance-matched, ``nu > 2``) or
    ``"iqr"`` (IQR-matched, ``nu <= 2``). See the module docstring.
    """
    if inv_nu <= _EPS:
        return float("inf"), float(noise_std), "gaussian"
    nu = 1.0 / float(inv_nu)
    if nu > 2.0:
        scale = float(noise_std) * np.sqrt((nu - 2.0) / nu)
        return nu, float(scale), "variance"
    # Infinite variance: match the inter-quartile spread instead.
    half_iqr_t = _student_t_upper_quartile(nu)
    scale = float(noise_std) * _NORM_IQR_HALF / half_iqr_t
    return nu, float(scale), "iqr"


def _excess_kurtosis_theoretical(inv_nu: float) -> float:
    """Theoretical excess kurtosis of the (scaled) Student-t noise.

    ``0`` for Gaussian (``inv_nu = 0``); ``6 / (nu - 4)`` for ``nu > 4``;
    ``+inf`` for ``2 < nu <= 4`` (variance finite, kurtosis infinite);
    ``nan`` for ``nu <= 2`` (undefined). Scaling does not change kurtosis,
    so this is a property of ``nu`` alone.
    """
    if inv_nu <= _EPS:
        return 0.0
    nu = 1.0 / float(inv_nu)
    if nu > 4.0:
        return 6.0 / (nu - 4.0)
    if nu > 2.0:
        return float("inf")
    return float("nan")


def _standardise_columns(X: np.ndarray) -> np.ndarray:
    """Per-feature standardisation: each column gets mean 0, variance 1.

    Constant (zero-variance) columns are returned as zeros rather than
    amplified to floating-point noise. These arise whenever a feature's
    loading vector is all zero (inactive feature; probability
    ``sparsity ** K``), and the zero output is the mathematically correct
    result — there is no signal to standardise. Identical to the helper
    in the correlated-factor generator so both standardise the signal
    the same way.
    """
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    active = std > _EPS
    safe_std = np.where(active, std, 1.0)
    standardised = (X - mean) / safe_std
    return np.where(active, standardised, 0.0)


def simulate_heavy_tailed_t(
    *,
    N: int,
    K: int,
    D: Union[int, Sequence[int]],
    inv_nu: float,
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
    """Generate one T2.1 heavy-tailed-noise dataset.

    See the module docstring for the generative model and rationale.

    Parameters
    ----------
    N, K, D, M, sparsity, a_alpha, b_alpha, a_tau, b_tau, center, seed
        Forwarded to :func:`simulate_linear_sparse` to produce the Tier 1
        latent factor structure (Z, W, support masks) deterministically
        from ``seed``. The noisy Y returned by the inner simulator is
        discarded — we re-add heavy-tailed noise after the (identity)
        observation map.
    inv_nu
        Reciprocal Student-t degrees of freedom, the sweep coordinate.
        ``inv_nu = 0`` recovers the Gaussian baseline (``nu = inf``);
        ``inv_nu = 1`` is the Cauchy endpoint (``nu = 1``). Larger
        ``inv_nu`` => heavier tails; see ``outlier_rate`` /
        ``excess_kurtosis_theoretical`` in the returned ``config`` for the
        empirical and theoretical interpretation.
    noise_std
        Baseline noise scale ``sigma``. The noise is matched to
        ``N(0, sigma**2)`` (variance-matched for ``nu > 2``, IQR-matched
        for ``nu <= 2``) so the sweep isolates the noise *shape* from its
        magnitude. The same value is used at every ``inv_nu``.

    Returns
    -------
    LinearSparseSim
        Compatible with the Tier 1 / Tier 2 runner and metrics pipeline:

        * ``data``: noisy observed views (active features ~ unit-variance
          signal plus heavy-tailed noise; inactive features pure noise).
        * ``Z``, ``W``, ``support_masks``, ``alphas``, ``taus``: identical
          to the underlying Tier 1 simulator's output, and identical
          across the inv_nu sweep at a fixed seed.
        * ``means``: the standardised *noiseless linear signal* ``mu_std``
          (the recovery target). Identical across the inv_nu sweep at a
          fixed seed — only the noise added on top changes.
        * ``config``: extended with the T2.1 provenance keys listed in the
          module docstring.
    """
    if inv_nu < 0:
        raise ValueError("inv_nu must be >= 0.")
    if inv_nu > 1.0 + _EPS:
        raise ValueError(
            "inv_nu must be <= 1 (nu >= 1); the Cauchy endpoint nu=1 "
            "(inv_nu=1) is the heaviest tail supported."
        )
    if noise_std <= 0:
        raise ValueError("noise_std must be > 0.")

    # 1) Latent structure (validation of N, K, D, M, sparsity and the
    # Gamma priors happens inside simulate_linear_sparse). The noisy Y
    # and means produced there are discarded; we re-add noise below.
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

    # Noise distribution parameters for this inv_nu.
    nu, scale, mode = _noise_params(inv_nu, noise_std)
    excess_kurt = _excess_kurtosis_theoretical(inv_nu)
    noise_distribution = "gaussian" if mode == "gaussian" else "student_t"

    # Separate RNG for the additive noise, keyed on (seed, inv_nu) so the
    # noise pattern is reproducible per cell while different inv_nu at the
    # same seed get fresh, independent draws. (round(inv_nu*1e4) maps the
    # grid to distinct integers: 0, 333, 1000, 2000, 2500, 3333, 10000.)
    noise_seed_seq = np.random.SeedSequence(
        (int(seed), int(round(float(inv_nu) * 10_000)))
    )
    noise_rng = np.random.default_rng(noise_seed_seq)

    thr = _OUTLIER_SIGMA * float(noise_std)

    Y_views: List[np.ndarray] = []
    mu_std_views: List[np.ndarray] = []
    sd_eta_per_view: List[float] = []
    outlier_per_view: List[float] = []

    for Wm in base.W:
        # 2) Linear signal.
        eta = base.Z @ Wm.T

        # 3) Global per-view rescaling (single scalar — preserves the
        # per-feature signal heterogeneity inherited from W).
        sd_eta = float(np.std(eta))
        eta_tilde = eta / max(sd_eta, _EPS)

        # Apply the linear observation map.
        mu = eta_tilde

        # 5) Standardise the noiseless signal per feature so the sweep
        # isolates the noise shape from SNR. Inactive features -> 0.
        mu_std = _standardise_columns(mu)

        # 6) Additive heavy-tailed noise (the T2.1 perturbation).
        if mode == "gaussian":
            raw = noise_rng.standard_normal(mu_std.shape)
        else:
            raw = noise_rng.standard_t(nu, size=mu_std.shape)
        noise = raw * scale
        Y = mu_std + noise
        if center:
            Y = Y - Y.mean(axis=0, keepdims=True)

        # Tail diagnostic: empirical Pr(|noise| > 3 * sigma_baseline).
        outlier_per_view.append(float(np.mean(np.abs(noise) > thr)))

        Y_views.append(Y)
        mu_std_views.append(mu_std)
        sd_eta_per_view.append(sd_eta)

    data = {f"M{m}": Y_views[m] for m in range(len(Y_views))}
    config = dict(base.config)
    config.update(
        inv_nu=float(inv_nu),
        nu=float(nu),                       # inf at inv_nu=0 (-> None in JSONL)
        noise_distribution=noise_distribution,
        noise_scale=float(scale),
        noise_scale_mode=mode,              # gaussian | variance | iqr
        noise_std=float(noise_std),
        outlier_threshold_sigma=float(_OUTLIER_SIGMA),
        outlier_rate=float(np.mean(outlier_per_view)),
        outlier_rate_per_view=outlier_per_view,
        excess_kurtosis_theoretical=float(excess_kurt),  # inf/nan -> None in JSONL
        eta_tilde_sd_per_view=sd_eta_per_view,
        simulator="heavy_tailed_t",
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
