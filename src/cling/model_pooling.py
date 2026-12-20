"""Pooled CLING variant — full Gamma-Gamma local precision hierarchy.

The local scale ``phi^m_d`` is shared across the factor plate (indexed by
``d`` only) and is selected with ``variant="cling_pooling"``. The canonical CLING model
(:class:`cling.CLINGModel`) instead uses a factor-specific ``phi^m_{d,k}``.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import CLINGHyperparameters, ModelOptions
from .data import MultiviewDataset
from .model_base import _CLINGModelBase
from .nodes import Alpha, Delta, Eta, Factors, Loadings, Observations, Phi, Tau
from .utils import pca_initialization, random_initialization


class CLINGModelPooling(_CLINGModelBase):
    """Pooled CLING variant (Cross-View Latent Integration via Nonparametric Gamma Shrinkage).

    Loadings prior: ``W^m_{d,k} | gamma^m_k, alpha^m_{d,k} ~ N(0, (gamma^m_k alpha^m_{d,k})^{-1})``,
    with ``alpha^m_{d,k} ~ Ga(a_alpha, b_alpha * phi^m_d)`` (Gamma-Gamma hierarchy)
    and ``gamma^m_k = prod_{j<=k} delta^m_j`` (cumulative shrinkage). The local
    scale ``phi^m_d`` is shared across the factor plate (pooling); the canonical
    :class:`cling.CLINGModel` uses a factor-specific ``phi^m_{d,k}`` instead.

    Factors prior: ``Z_{n, k} ~ N(0, 1)`` by default, or
    ``Z_{n, k} ~ N(0, eta_{g(n), k}^{-1})`` when ``ard_factors`` is
    resolved to ``True`` (auto at ``G > 1``).
    """

    def __init__(
        self,
        dataset: MultiviewDataset,
        K: int,
        hp: CLINGHyperparameters,
        factors: Factors,
        observations: List[Observations],
        loadings: List[Loadings],
        alpha: List[Alpha],
        phi: List[Phi],
        tau: List[Tau],
        delta: List[Delta],
        eta: Optional[Eta] = None,
    ):
        super().__init__(dataset, K, hp, factors, observations, loadings, tau, eta=eta)
        self.alpha = alpha
        self.phi = phi
        self.delta = delta
        self._wire()
        # Populate the residual cache for the rank-1 inner-loop optimisation.
        self._refresh_residual_cache()

    # --- wiring -------------------------------------------------------
    def _wire(self) -> None:
        if self.eta is not None:
            self.eta.set_neighbours(self.factors)
        self.factors.set_neighbours(
            self.observations, self.loadings, self.tau, eta=self.eta,
        )
        for m in range(self.M):
            self.observations[m].set_neighbours(self.loadings[m], self.tau[m])
            self.loadings[m].set_neighbours(
                self.alpha[m], self.factors, self.observations[m], self.tau[m], self.delta[m]
            )
            self.alpha[m].set_neighbours(self.loadings[m], self.delta[m], self.phi[m])
            self.phi[m].set_neighbours(self.alpha[m])
            self.tau[m].set_neighbours(self.observations[m], self.loadings[m], self.factors)
            self.delta[m].set_neighbours(self.loadings[m], self.alpha[m])

    # --- one VI sweep -------------------------------------------------
    def update_step(self) -> None:
        # Sweep order: η → cache → Z → W → ŷ² refresh → τ → α / φ / δ.
        # η before cache so _eta_expanded reflects the just-updated η;
        # cache before Z so the K-column sweep reads pre-masked τ once.
        # When self.eta is None, _sweep_eta is a no-op and the cache's
        # _eta_expanded slot is None.
        self._sweep_eta()
        self._sweep_latents()
        self._sweep_tau()
        for m in range(self.M):
            self.alpha[m].update()
        for m in range(self.M):
            self.phi[m].update()
        for m in range(self.M):
            self.delta[m].update()

    # --- ELBO ---------------------------------------------------------
    def compute_elbo(self) -> float:
        total = self.factors.elbo()
        if self.eta is not None:
            total += self.eta.elbo()
        for m in range(self.M):
            total += (
                self.loadings[m].elbo()
                + self.alpha[m].elbo()
                + self.phi[m].elbo()
                + self.observations[m].elbo()
                + self.tau[m].elbo()
                + self.delta[m].elbo()
            )
        return float(total)

    # --- pruning ------------------------------------------------------
    def _prune_factor_nodes(self, active_mask: np.ndarray) -> None:
        for m in range(self.M):
            self.alpha[m].prune(active_mask)
            self.delta[m].prune(active_mask)


# --- builder ----------------------------------------------------------
def build_model_pooling(
    dataset: MultiviewDataset,
    options: ModelOptions,
    hp: Optional[CLINGHyperparameters] = None,
) -> CLINGModelPooling:
    """Construct a fresh pooled CLING (``cling_pooling``) model from a dataset.

    The ``ard_factors`` option resolves at build time: ``None``
    (default) means "auto" — ``True`` iff the dataset has ``G > 1``,
    otherwise ``False``. Users may force either way; at ``G = 1`` and
    ``ard_factors=False`` (the default) no :class:`Eta` is constructed
    and Z carries the N(0, 1) prior.
    """
    hp = hp or CLINGHyperparameters()
    rng = np.random.default_rng(options.seed)

    N, M, D = dataset.N, dataset.M, dataset.D
    K = options.K_init

    if options.init_mode == "pca":
        Z_init, W_inits = pca_initialization(dataset.centered_views, K, seed=options.seed)
    elif options.init_mode == "random":
        Z_init, W_inits = random_initialization(rng, N, D, K)
    else:
        raise ValueError(
            f"init_mode must be 'pca' or 'random'; got {options.init_mode!r}."
        )

    # Resolve ard_factors: None means auto (True iff G > 1).
    ard_factors = options.ard_factors
    if ard_factors is None:
        ard_factors = dataset.G > 1
    else:
        ard_factors = bool(ard_factors)

    factors = Factors(N=N, K=K, M=M, D=D, mu_init=Z_init, var_init=np.ones((N, K)))

    observations: List[Observations] = []
    loadings: List[Loadings] = []
    alpha: List[Alpha] = []
    phi: List[Phi] = []
    tau: List[Tau] = []
    delta: List[Delta] = []

    for m in range(M):
        observations.append(
            Observations(
                data=dataset.centered_views[m],
                m=m, N=N, K=K, M=M, D=D,
                data_mean=dataset.feature_means[m],
                G=dataset.G,
                group_ix=dataset.group_ix,
            )
        )
        loadings.append(
            Loadings(
                m=m, N=N, K=K, M=M, D=D,
                mu_init=W_inits[m], var_init=np.ones((D[m], K)),
            )
        )
        phi.append(
            Phi(
                a_phi=hp.precision.a_phi, b_phi=hp.precision.b_phi,
                b_alpha=hp.precision.b_alpha,
                m=m, N=N, K=K, M=M, D=D,
            )
        )
        delta.append(
            Delta(
                a1=hp.shrinkage.a1, b1=hp.shrinkage.b1,
                a2=hp.shrinkage.a2, b2=hp.shrinkage.b2,
                m=m, N=N, K=K, M=M, D=D,
            )
        )
        alpha.append(
            Alpha(
                a_alpha=hp.precision.a_alpha, b_alpha=hp.precision.b_alpha,
                m=m, N=N, K=K, M=M, D=D,
            )
        )
        tau.append(
            Tau(
                a0=hp.noise.a_tau, b0=hp.noise.b_tau,
                m=m, N=N, K=K, M=M, D=D,
                G=dataset.G,
                group_ix=dataset.group_ix,
                N_per_group=dataset.N_per_group,
            )
        )

    eta: Optional[Eta] = None
    if ard_factors:
        eta = Eta(
            a_eta=hp.latent_ard.a_eta,
            b_eta=hp.latent_ard.b_eta,
            N=N, K=K,
            G=dataset.G,
            group_ix=dataset.group_ix,
            N_per_group=dataset.N_per_group,
        )

    return CLINGModelPooling(
        dataset=dataset, K=K, hp=hp,
        factors=factors, observations=observations,
        loadings=loadings, alpha=alpha, phi=phi, tau=tau, delta=delta,
        eta=eta,
    )


__all__ = ["CLINGModelPooling", "build_model_pooling"]
