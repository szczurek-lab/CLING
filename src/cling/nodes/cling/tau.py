"""Per-feature noise precision ``tau`` for a single view, group-aware."""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.special import digamma, gammaln

from ...utils import EPS, log_eps
from ..base import VariationalNode


class Tau(VariationalNode):
    """q(tau^{g,m}_d) = Ga(a, b) with prior Ga(a0, b0).

    Posterior parameters are stored as ``(G, D_m)`` arrays. When the
    dataset has a single group (``groups=None`` in
    :class:`MultiviewDataset`), ``G = 1`` and the storage is
    ``(1, D_m)``. The :meth:`E_tau_expanded` accessor broadcasts the
    posterior mean to ``(N, D_m)`` via ``group_ix``, which lets
    consumers (Z / W updates) treat τ as a per-sample quantity without
    knowing about groups. With ``G = 1`` the broadcast is constant
    across the sample axis, recovering today's per-feature τ
    semantics bit-identically.
    """

    def __init__(
        self,
        a0: float,
        b0: float,
        m: int,
        N: int,
        K: int,
        M: int,
        D: List[int],
        G: int,
        group_ix: np.ndarray,
        N_per_group: np.ndarray,
    ):
        self.a0 = float(a0)
        self.b0 = float(b0)
        self.m = int(m)
        self.N = int(N)
        self.K = int(K)
        self.M = int(M)
        self.D = list(D)

        self.G = int(G)
        self.group_ix = np.asarray(group_ix, dtype=np.int64)
        self.N_per_group = np.asarray(N_per_group, dtype=np.int64)

        Dm = self.D[self.m]
        # Placeholder; set_neighbours overwrites with the actual
        # per-(group, feature) obs counts. Using N_per_group here gives
        # a sane initial moment regardless of which set_neighbours
        # ordering the variant builder uses.
        self.vi_a = self.a0 + np.broadcast_to(
            self.N_per_group[:, None].astype(float), (self.G, Dm)
        ).copy() / 2.0
        self.vi_b = self.vi_a.copy()
        self.residual_squared_half: np.ndarray = np.zeros((self.G, Dm))

    # --- wiring -------------------------------------------------------
    def set_neighbours(self, observations, loadings, factors) -> None:
        self.observations = observations
        self.loadings = loadings
        self.factors = factors

        # obs_count_per_group has shape (G, D_m): the number of observed
        # entries for each (group, feature) cell.
        self.vi_a = self.a0 + self.observations.obs_count_per_group / 2.0
        self._initialise_constants()
        self._refresh_moments()

    def _initialise_constants(self) -> None:
        Dm = self.D[self.m]
        n_cells = self.G * Dm
        self.log_gamma_a0 = gammaln(self.a0)
        self.log_gamma_vi_a = gammaln(self.vi_a)                    # (G, D_m)
        self.digamma_vi_a = digamma(self.vi_a)                      # (G, D_m)
        # KL constant: prior contributes one ``-gammaln(a0) +
        # a0 * log(b0)`` term per (g, d) cell. With G = 1 this reduces
        # to ``-Dm * gammaln(a0) + Dm * a0 * log(b0)`` exactly.
        self.kl_const = (
            -n_cells * self.log_gamma_a0
            + n_cells * self.a0 * log_eps(self.b0, EPS)
        )
        self.entropy_const = (
            float(np.sum(self.vi_a))
            + float(np.sum(self.log_gamma_vi_a))
            + float(np.sum((1.0 - self.vi_a) * self.digamma_vi_a))
        )

    # --- moments ------------------------------------------------------
    def _refresh_moments(self) -> None:
        self.vi_b = np.maximum(self.vi_b, EPS)
        self.E_tau = self.vi_a / self.vi_b                          # (G, D_m)
        self.E_log_tau = -log_eps(self.vi_b, EPS) + self.digamma_vi_a

    def E_tau_expanded(self) -> np.ndarray:
        """Return ``E[tau]`` broadcast to ``(N, D_m)`` via ``group_ix``.

        With ``G = 1`` this returns a ``(N, D_m)`` view where every row
        equals ``E_tau[0]``, equivalent to today's
        ``E_tau[None, :]``-broadcast pattern.
        """
        return self.E_tau[self.group_ix]

    def E_log_tau_expanded(self) -> np.ndarray:
        """Return ``E[log tau]`` broadcast to ``(N, D_m)`` via ``group_ix``."""
        return self.E_log_tau[self.group_ix]

    def refresh_residual(self) -> None:
        """Recompute the per-(group, feature) residual sum.

        For each ``(g, d)``:

            residual_squared_half[g, d]
                = 0.5 * sum_{n: g(n) = g} mask[n, d] *
                        E[(Y[n, d] - sum_k W[d, k] Z[n, k])^2]

        The full expansion is ``Y^2 - 2 Y E[Y_hat] + E[Y_hat^2]``,
        each multiplied by the mask. The per-sample term is then
        scattered into the (G, D_m) accumulator via ``np.add.at`` so
        each sample contributes to its own group only.

        With ``G = 1`` the accumulator collapses to a single row whose
        values are the global ``0.5 * sum_n mask * (...)`` per feature
        — the previous per-feature residual sum, just stored with a
        leading singleton axis.
        """
        Y = self.observations.Y
        mask = self.observations.mask
        E_y_hat = self.loadings.E_y_hat
        E_y_hat_sq = self.loadings.E_y_hat_squared
        per_sample = 0.5 * mask * (
            Y * Y - 2.0 * Y * E_y_hat + E_y_hat_sq
        )                                                           # (N, D_m)

        if self.G == 1:
            self.residual_squared_half = per_sample.sum(axis=0, keepdims=True)
        else:
            self.residual_squared_half.fill(0.0)
            np.add.at(self.residual_squared_half, self.group_ix, per_sample)

    # --- update -------------------------------------------------------
    def update(self) -> None:
        self.refresh_residual()
        self.vi_b = self.b0 + self.residual_squared_half
        self._refresh_moments()

    # --- ELBO ---------------------------------------------------------
    def elbo(self) -> float:
        kl = (
            self.kl_const
            + (self.a0 - 1.0) * float(np.sum(self.E_log_tau))
            - self.b0 * float(np.sum(self.E_tau))
        )
        entropy = self.entropy_const - float(np.sum(log_eps(self.vi_b, EPS)))
        return kl + entropy


__all__ = ["Tau"]
