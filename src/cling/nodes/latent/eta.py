"""Group-factor ARD precision ``eta_{g, k}`` on the latent factors Z.

The variational posterior is

    q(eta_{g, k}) = Gamma(vi_a_{g, k}, vi_b_{g, k}),    shape (G, K)

with prior

    p(eta_{g, k}) = Gamma(a_eta, b_eta).

The CAVI update (given the current ``q(Z)``) is

    vi_a_{g, k} = a_eta + N_g / 2
    vi_b_{g, k} = b_eta + (1/2) * sum_{n: g(n) = g}  ⟨Z_{n, k}^2⟩

so ``vi_a`` depends only on the group sizes — constant across k for a
fixed group and constant during fitting — and ``vi_b`` tracks the
within-group second moment of Z column k. The :meth:`E_eta_expanded`
accessor broadcasts ``E[eta]`` to ``(N, K)`` via ``group_ix`` so
:class:`Factors` can use it as a per-sample prior precision without
knowing about groups.

Storage shape contract
----------------------
Both ``vi_a`` and ``vi_b`` are materialised at shape ``(G, K)`` even
though ``vi_a`` is mathematically constant across the factor axis.
Two reasons for the explicit broadcast:

1. :meth:`prune` slices ``vi_a[:, active_mask]`` on axis 1; that fails
   with an ``IndexError`` if ``vi_a`` was stored at shape ``(G, 1)``
   and ``active_mask`` is length-``K``.

2. The ELBO term ``Σ_{g, k} (1 - vi_a) * ψ(vi_a)`` is the sum over
   ``G * K`` cells of identical contributions. Letting numpy broadcast
   it from ``(G, 1)`` would silently sum only ``G`` cells, undercounting
   the KL by a factor of ``K``.

Initialisation
--------------
The naïve init ``vi_a = a_eta + N_g / 2``, ``vi_b = b_eta`` is **wrong**
with ``b_eta = 1e-14`` (the MOFA+ AlphaZ default): it gives
``E[eta] ≈ N_g * 10**14``, which collapses Z to zero on the first sweep
before :meth:`update` ever runs. Instead we initialise with
``vi_a = vi_b = 1`` so ``E[eta] = 1`` — the effective N(0, 1) prior on
Z — and rely on the CAVI schedule to call ``eta.update()`` *before* the
first Z sweep, which sets ``q(eta)`` data-consistently from the initial
``Σ⟨Z²⟩``. See ``_CLINGModelBase.update_step`` for the sweep order.
"""

from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln

from ...utils import EPS, log_eps
from ..base import VariationalNode


class Eta(VariationalNode):
    """q(eta_{g, k}) = Ga(a, b), shape ``(G, K)``."""

    def __init__(
        self,
        a_eta: float,
        b_eta: float,
        N: int,
        K: int,
        G: int,
        group_ix: np.ndarray,
        N_per_group: np.ndarray,
    ):
        self.a_eta = float(a_eta)
        self.b_eta = float(b_eta)
        self.N = int(N)
        self.K = int(K)
        self.G = int(G)
        self.group_ix = np.asarray(group_ix, dtype=np.int64)
        self.N_per_group = np.asarray(N_per_group, dtype=np.int64)

        # Initialise q(eta) with E[eta_{g, k}] = 1 (see module docstring).
        # The first eta.update() — scheduled before the first Z sweep
        # by _CLINGModelBase.update_step — overwrites these with the
        # actual data-consistent posterior parameters.
        self.vi_a = np.ones((self.G, self.K))
        self.vi_b = np.ones((self.G, self.K))
        self._refresh_moments()

    # --- wiring -------------------------------------------------------
    def set_neighbours(self, factors) -> None:
        self.factors = factors

    # --- moments ------------------------------------------------------
    def _refresh_moments(self) -> None:
        self.vi_b = np.maximum(self.vi_b, EPS)
        self.E_eta = self.vi_a / self.vi_b                          # (G, K)
        self.E_log_eta = digamma(self.vi_a) - log_eps(self.vi_b, EPS)

    def E_eta_expanded(self) -> np.ndarray:
        """Return ``E[eta]`` broadcast to ``(N, K)`` via ``group_ix``."""
        return self.E_eta[self.group_ix]

    def E_log_eta_expanded(self) -> np.ndarray:
        """Return ``E[log eta]`` broadcast to ``(N, K)`` via ``group_ix``."""
        return self.E_log_eta[self.group_ix]

    # --- update -------------------------------------------------------
    def update(self) -> None:
        """CAVI step:  vi_a = a_eta + N_g/2,  vi_b = b_eta + (1/2) Σ_g ⟨Z²⟩.

        ``vi_a`` is constant across the factor axis (it depends only on
        group sizes), but is materialised at shape ``(G, K)`` so that
        downstream pruning and ELBO accumulation behave correctly —
        see the module docstring's "Storage shape contract" section.
        """
        E_z2 = self.factors.E_z_squared                             # (N, K)
        S_gk = np.zeros((self.G, self.K))
        np.add.at(S_gk, self.group_ix, E_z2)                         # (G, K)

        # Per-group ``a_eta + N_g/2``, broadcast to (G, K) and copied
        # into a contiguous writable array. ``np.broadcast_to`` returns
        # a read-only view with stride 0 on the broadcast axis; the
        # ``.copy()`` materialises full storage so later in-place
        # operations and axis-1 slicing in :meth:`prune` work.
        vi_a_per_group = self.a_eta + self.N_per_group.astype(float) / 2.0
        self.vi_a = np.broadcast_to(
            vi_a_per_group[:, None], (self.G, self.K)
        ).copy()
        self.vi_b = self.b_eta + 0.5 * S_gk
        self._refresh_moments()

    # --- ELBO ---------------------------------------------------------
    def elbo(self) -> float:
        """KL[q(eta) || p(eta)] contribution to the model ELBO.

        Same Gamma-Gamma KL structure as :class:`Tau.elbo`, summed over
        the ``(G, K)`` cells of the posterior. ``vi_a`` may vary across
        groups (different ``N_g``) so we recompute ``log Γ(vi_a)`` and
        ``ψ(vi_a)`` each call rather than caching them — they only
        change when the model is built or pruned.
        """
        n_cells = self.G * self.K
        log_gamma_a0 = gammaln(self.a_eta)
        log_gamma_vi_a = gammaln(self.vi_a)
        digamma_vi_a = digamma(self.vi_a)

        kl = (
            -n_cells * log_gamma_a0
            + n_cells * self.a_eta * log_eps(self.b_eta, EPS)
            + (self.a_eta - 1.0) * float(np.sum(self.E_log_eta))
            - self.b_eta * float(np.sum(self.E_eta))
        )
        entropy = (
            float(np.sum(self.vi_a))
            + float(np.sum(log_gamma_vi_a))
            + float(np.sum((1.0 - self.vi_a) * digamma_vi_a))
            - float(np.sum(log_eps(self.vi_b, EPS)))
        )
        return kl + entropy

    # --- pruning ------------------------------------------------------
    def prune(self, active_mask: np.ndarray) -> None:
        self.K = int(active_mask.sum())
        self.vi_a = self.vi_a[:, active_mask]
        self.vi_b = self.vi_b[:, active_mask]
        self._refresh_moments()


__all__ = ["Eta"]
