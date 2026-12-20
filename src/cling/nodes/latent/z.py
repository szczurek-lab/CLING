"""Latent factor matrix ``Z``."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from ...utils import EPS, log_eps
from ..base import VariationalNode

if TYPE_CHECKING:
    # Imported under TYPE_CHECKING to avoid a circular import at runtime:
    # ``latent/__init__.py`` re-exports both Factors and Eta, so the modules
    # cannot import each other eagerly. With ``from __future__ import
    # annotations`` at the top of the module, the ``Optional[Eta]``
    # annotation below is already lazy and resolves to a string at
    # runtime, so this conditional import is enough for mypy without
    # incurring the cycle at import time.
    from .eta import Eta


class Factors(VariationalNode):
    """q(Z) = N(mu, diag(sigma2)) with Normal prior on each entry.

    Z has shape ``(N, K)``. The prior on ``z_{n, k}`` is

    * ``N(0, 1)`` when :class:`Eta` is not wired (single-group default), or
    * ``N(0, ⟨η_{g(n), k}⟩^{-1})`` when the group-factor ARD precision
      ``η`` is wired in. With ``G = 1`` and the default initialisation
      of ``Eta`` (``E[η] = 1`` on the first sweep), the two paths are
      numerically identical until the data starts speaking — see
      :class:`Eta`'s initialisation note.
    """

    def __init__(
        self,
        N: int,
        K: int,
        M: int,
        D: List[int],
        mu_init: np.ndarray | None = None,
        var_init: np.ndarray | None = None,
    ):
        self.N = int(N)
        self.K = int(K)
        self.M = int(M)
        self.D = list(D)

        if mu_init is None:
            mu_init = np.zeros((self.N, self.K))
        if var_init is None:
            var_init = np.ones((self.N, self.K))

        self.vi_mu = np.asarray(mu_init, dtype=float).copy()
        self.vi_var = np.maximum(np.asarray(var_init, dtype=float).copy(), EPS)

        # η is optional and wired via :meth:`set_neighbours`. The explicit
        # ``Optional[Eta]`` annotation keeps mypy from narrowing the
        # attribute to the literal ``None`` type at construction time —
        # without it, mypy would flag every later ``if self.eta is not None``
        # branch as unreachable, even though ``set_neighbours`` reassigns
        # the slot to a real :class:`Eta` instance. The annotation is
        # already lazy (PEP 563) because of ``from __future__ import
        # annotations`` at the top of the module, so the ``Eta`` reference
        # resolves via the ``TYPE_CHECKING`` import above without
        # introducing a runtime cycle.
        self.eta: Optional[Eta] = None

        # Sweep-level caches populated by ``_CLINGModelBase._cache_sweep_arrays``
        # before the K-column Z sweep:
        #   _mask_tau[m]  has shape (N, D_m), one per view (m = 0..M-1)
        #   _eta_expanded has shape (N, K) when η is wired, else None
        # If left empty / None (e.g. when tests call ``Factors.update``
        # directly without going through the model), :meth:`update` will
        # populate them on the fly from the wired neighbours so the
        # per-column path always reads valid data.
        self._mask_tau: List[np.ndarray] = []
        self._eta_expanded: Optional[np.ndarray] = None

        self._refresh_moments()

    # --- moments ------------------------------------------------------
    def _refresh_moments(self) -> None:
        self.vi_var = np.maximum(self.vi_var, EPS)
        self.E_z = self.vi_mu
        self.E_z_squared = self.vi_var + self.vi_mu ** 2

    # --- wiring -------------------------------------------------------
    def set_neighbours(self, observations, loadings, tau, eta=None) -> None:
        """Hook up the Markov blanket.

        ``eta`` is optional: pass ``None`` (the default) for the N(0, 1)
        prior path; pass an :class:`Eta` instance to wire in the
        group-factor ARD precision on Z.
        """
        self.observations = observations
        self.loadings = loadings
        self.tau = tau
        self.eta = eta

    # --- updates ------------------------------------------------------
    def update_k(self, k: int) -> None:
        """Coordinate-ascent update for column ``k`` of ``Z``.

        Uses the cached per-view residual ``R_m = mask * (Y - Z W^T)``
        maintained on each :class:`Observations` node. The "partial
        residual excluding factor k" is

            mask * (Y - sum_{j != k} Z[:, j] W[:, j]^T)
                = R_m + mask * outer(Z_old[:, k], W[:, k])

        which costs ``O(N * D_m)`` per view (no full ``W @ Z.T``
        matmul). After the column is updated, ``R_m`` is brought back in
        sync via a rank-1 delta of cost ``O(N * D_m)``, so the per-Z-
        column update is ``O(N * D_total)`` rather than
        ``O(K * N * D_total)`` as in the pre-refactor implementation.

        Group / ARD support
        -------------------
        The per-sample precision and mean numerator both consume the
        sweep-level cache ``self._mask_tau[m] = mask[m] * τ.E_tau_expanded()``
        for every view (computed once per sweep in
        ``_CLINGModelBase._cache_sweep_arrays``). The per-sample prior
        precision is ``self._eta_expanded[:, k]`` when η is wired, else
        the scalar ``1.0`` (today's N(0, 1) prior).

        With ``G = 1`` and ``self.eta is None`` (the default at
        ``ard_factors=False``) ``self._eta_expanded`` is ``None`` and
        ``self._mask_tau`` is constant across the sample axis, so the
        update reduces to the previous N(0, 1)-prior form exactly.
        """
        z_old_k = self.E_z[:, k].copy()
        # Accumulators for the K-column update. Both are (N,) ndarrays.
        # Naming: ``data_prec_n`` aggregates the per-sample data
        # precision over views; ``mean_num_n`` aggregates the mean
        # numerator. The final posterior variance and mean for column
        # ``k`` are derived from these in the closing block.
        mean_num_n: np.ndarray = np.zeros(self.N)
        data_prec_n: np.ndarray = np.zeros(self.N)

        # Read or recompute per-view mask_tau cache.
        mask_tau_list = self._mask_tau if self._mask_tau else None

        # First pass: aggregate precision and mean-update numerator
        # over the views using each view's cached residual and τ-expansion.
        for m in range(self.M):
            mask = self.observations[m].mask
            if mask_tau_list is not None:
                mask_tau = mask_tau_list[m]
            else:
                # Fallback for tests that call ``factors.update_k``
                # without first populating the sweep cache.
                mask_tau = mask * self.tau[m].E_tau_expanded()
            Wm = self.loadings[m].E_w
            Ew2_k = self.loadings[m].E_w_squared[:, k]
            R_m = self.observations[m].residual_mean

            w = Wm[:, k]
            data_prec_n += mask_tau @ Ew2_k
            # Distribute the product over R + z_old * w instead of
            # materializing an N x D partial residual for each column.
            mean_num_n += np.einsum("nd,nd,d->n", mask_tau, R_m, w)
            mean_num_n += z_old_k * (mask_tau @ (w * w))

        # Per-sample prior precision. With η wired, this is the
        # group-indexed ⟨η_{g(n), k}⟩, shape (N,). Without η it's the
        # scalar 1.0 (N(0, 1) prior on Z), broadcast across n.
        prior_prec_n: np.ndarray
        if self.eta is not None:
            if self._eta_expanded is not None:
                prior_prec_n = self._eta_expanded[:, k]
            else:
                # Fallback (test path): same value, computed inline.
                prior_prec_n = self.eta.E_eta[self.eta.group_ix, k]
        else:
            prior_prec_n = np.ones(self.N)

        # Closing block: derive posterior variance σ² and mean μ for
        # column k from the accumulated data precision + prior precision
        # and the mean numerator.
        vi_var_k: np.ndarray = 1.0 / np.maximum(data_prec_n + prior_prec_n, EPS)
        vi_mu_k: np.ndarray = mean_num_n * vi_var_k

        self.vi_var[:, k] = np.maximum(vi_var_k, EPS)
        self.vi_mu[:, k] = vi_mu_k
        self.E_z_squared[:, k] = self.vi_var[:, k] + vi_mu_k ** 2

        # Second pass: rank-1 update of every view's residual cache so
        # subsequent column updates (in this or the next sweep) see
        # fresh data.
        dz = z_old_k - vi_mu_k
        for m in range(self.M):
            Wm = self.loadings[m].E_w
            self.observations[m].apply_rank1_delta(dz, Wm[:, k])

    def update(self) -> None:
        """Sweep all columns once.

        Used by tests and ad-hoc scripts. Populates the sweep caches
        from the currently-wired neighbours so the per-column path
        finds valid data. The inference loop instead calls
        :meth:`update_k` after ``_CLINGModelBase._cache_sweep_arrays``
        has filled the caches at the model level.
        """
        self._mask_tau = [
            obs.mask * tau.E_tau_expanded()
            for obs, tau in zip(self.observations, self.tau)
        ]
        self._eta_expanded = (
            self.eta.E_eta_expanded() if self.eta is not None else None
        )
        for k in range(self.K):
            self.update_k(k)

    # --- ELBO ---------------------------------------------------------
    def elbo(self) -> float:
        """Z's ELBO contribution.

        Without η (default): the standard N(0, 1) prior contribution
        ``0.5 * N * K - 0.5 * Σ E[Z²] + 0.5 * Σ log σ²``.

        With η wired: the per-sample prior precision becomes
        ``⟨η_{g(n), k}⟩`` and the contribution is

            (1/2) * N * K
            + (1/2) Σ_{n, k} ⟨log η_{g(n), k}⟩
            - (1/2) Σ_{n, k} ⟨η_{g(n), k}⟩ ⟨Z_{n, k}²⟩
            + (1/2) Σ log σ²_{n, k}

        With ``G = 1`` and the default ``E[η] = 1`` after the first
        update, the η-wired form is numerically equal to the unwired
        form up to FP reordering.
        """
        entropy = 0.5 * float(np.sum(log_eps(self.vi_var, EPS)))
        base = 0.5 * self.N * self.K + entropy

        if self.eta is None:
            return base - 0.5 * float(np.sum(self.E_z_squared))

        E_log_eta_exp = self.eta.E_log_eta_expanded()                # (N, K)
        E_eta_exp = self.eta.E_eta_expanded()                         # (N, K)
        return (
            base
            + 0.5 * float(np.sum(E_log_eta_exp))
            - 0.5 * float(np.sum(E_eta_exp * self.E_z_squared))
        )

    # --- pruning ------------------------------------------------------
    def prune(self, active_mask: np.ndarray) -> None:
        self.K = int(active_mask.sum())
        self.vi_mu = self.vi_mu[:, active_mask]
        self.vi_var = self.vi_var[:, active_mask]
        self._refresh_moments()


__all__ = ["Factors"]
