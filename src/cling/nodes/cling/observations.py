"""Observed data ``Y`` for a single view."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ...utils import EPS, log_eps
from ..base import VariationalNode


class Observations(VariationalNode):
    """Observed-data node for view ``m``.

    Stores the centered (or raw) data, the NaN mask, per-(group, feature)
    observation counts, and a cached **mean residual matrix**

        R_m = mask * (Y - Z W^T)        # shape (N, D_m)

    The residual cache is the foundation of the rank-1 inference
    optimisation in :class:`Factors` and :class:`Loadings`: instead of
    recomputing the full ``W @ Z.T`` matmul inside every per-column
    update, those nodes read ``residual_mean``, derive the partial
    residual excluding the column being updated, and then apply a rank-1
    delta to keep ``residual_mean`` in sync. Per CAVI sweep this drops
    the dominant Z / W cost from ``O(K^2 * N * D_total)`` to
    ``O(K * N * D_total)``.

    The cache is filled by :meth:`refresh_residual_mean` after the model
    is wired and after every pruning event, and maintained incrementally
    by :meth:`apply_rank1_delta` during the column sweeps.

    Group support
    -------------
    The node accepts ``G`` and ``group_ix`` (defaulting to a single
    group when not provided, for backward compatibility) and computes
    ``obs_count_per_group`` of shape ``(G, D_m)``: the number of
    observed entries in each (group, feature) cell. This drives
    :class:`Tau`'s per-(group, feature) posterior and the likelihood
    ELBO term. With ``G = 1`` the array collapses to ``(1, D_m)``
    whose row equals the previous ``obs_count`` (``mask.sum(axis=0)``).
    """

    def __init__(
        self,
        data: np.ndarray,
        m: int,
        N: int,
        K: int,
        M: int,
        D: List[int],
        data_mean: Optional[np.ndarray] = None,
        G: int = 1,
        group_ix: Optional[np.ndarray] = None,
    ):
        self.m = int(m)
        self.N = int(N)
        self.K = int(K)
        self.M = int(M)
        self.D = list(D)

        self.data = np.asarray(data, dtype=float)
        self.mask = np.isfinite(self.data).astype(float)
        self.Y = np.nan_to_num(self.data, nan=0.0)
        self.data_mean: Optional[np.ndarray] = data_mean

        # Group bookkeeping for the per-(group, feature) τ posterior
        # and the group-aware likelihood ELBO. Defaults reproduce the
        # single-group case exactly.
        self.G = int(G)
        if group_ix is None:
            group_ix = np.zeros(self.N, dtype=np.int64)
        self.group_ix = np.asarray(group_ix, dtype=np.int64)

        Dm = self.D[self.m]
        # Per-(group, feature) count of observed entries: scatter the
        # mask into a (G, D_m) accumulator via the group index.
        self.obs_count_per_group = np.zeros((self.G, Dm), dtype=float)
        np.add.at(self.obs_count_per_group, self.group_ix, self.mask)
        # Backward-compatible per-feature count (kept for any consumers
        # that read it directly; equals ``mask.sum(axis=0)``).
        self.obs_count = self.obs_count_per_group.sum(axis=0)

        # Mean-residual cache; filled by `refresh_residual_mean` once the
        # model is wired (Z and W are then known) and maintained
        # incrementally during Z / W sweeps via `apply_rank1_delta`.
        self.residual_mean = np.zeros((self.N, Dm), dtype=float)

    def set_neighbours(self, loadings, tau) -> None:
        self.loadings = loadings
        self.tau = tau

    def update(self) -> None:
        return None

    # --- residual cache management ----------------------------------
    def refresh_residual_mean(self, Z: np.ndarray, W: np.ndarray) -> None:
        """Recompute ``residual_mean = mask * (Y - Z W^T)`` from scratch.

        Called once after the model is wired and again after every
        pruning event (which changes ``K`` and the latent block). Cost:
        one ``(N, D_m)`` matmul. Not called during the per-column
        sweeps; those use :meth:`apply_rank1_delta`.
        """
        self.residual_mean = self.mask * (self.Y - Z @ W.T)

    def apply_rank1_delta(self, dz: np.ndarray, dw: np.ndarray) -> None:
        """Add ``mask * outer(dz, dw)`` to the residual cache.

        Used after a single column ``k`` of ``Z`` or ``W`` has changed:

        * Z column ``k`` changed from ``z_old`` to ``z_new``
          (with W fixed): pass ``dz = z_old - z_new``, ``dw = W[:, k]``.
        * W column ``k`` changed from ``w_old`` to ``w_new``
          (with Z fixed): pass ``dz = Z[:, k]``, ``dw = w_old - w_new``.

        Algebra check (Z case, with old residual
        ``R = mask * (Y - Z_old W^T)``)::

            R + mask * outer(z_old - z_new, W[:, k])
            = mask * (Y - sum_j Z_old[:, j] W[:, j]^T
                          + z_old W[:, k]^T - z_new W[:, k]^T)
            = mask * (Y - sum_{j!=k} Z[:, j] W[:, j]^T - z_new W[:, k]^T)
            = mask * (Y - Z_new W^T)

        Same algebra holds for the W case by symmetry. Cost:
        ``O(N * D_m)``.
        """
        self.residual_mean += self.mask * np.outer(dz, dw)

    def elbo(self) -> float:
        """Likelihood ELBO contribution for this view.

        With group-aware τ of shape ``(G, D_m)``, the per-(group, feature)
        Gaussian log-likelihood term reads

            -0.5 * N_total * log(2π)
            + 0.5 * sum_{g, d} obs_count_per_group[g, d] * E[log τ^{g,m}_d]
            - sum_{g, d} E[τ^{g,m}_d] * residual_squared_half[g, d]

        The first term uses the total observation count (sum over G of
        ``obs_count_per_group``, equivalently ``mask.sum()``). The
        second uses ``obs_count_per_group * tau.E_log_tau``, both of
        shape ``(G, D_m)`` — using the global ``obs_count`` here would
        mis-weight ``⟨log τ⟩`` and silently break ELBO monotonicity
        when the per-group sample counts differ. With ``G = 1`` the
        sums reduce to the original ``(D_m,)`` expressions exactly.
        """
        log2pi = log_eps(2 * np.pi, EPS)
        const_term = -0.5 * float(np.sum(self.obs_count_per_group)) * log2pi
        tau_log_term = 0.5 * float(
            np.sum(self.obs_count_per_group * self.tau.E_log_tau)
        )
        quad_term = float(np.sum(self.tau.E_tau * self.tau.residual_squared_half))
        return const_term + tau_log_term - quad_term

    def get_raw_and_mean(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the raw view and feature means used to un-centre R² calcs.

        The ``mu`` returned by this method is shape-compatible with
        broadcasting against the ``(N, D_m)`` data array. The dispatch
        on ``data_mean.ndim`` handles three cases:

        ``data_mean is None``
            The data was not pre-centred; compute ``mu`` from the raw
            data via ``np.nanmean`` and return ``(Y_raw, mu)`` with
            ``mu`` shape ``(1, D_m)``.

        ``data_mean.ndim == 1``  *(global per-view centering)*
            Single per-feature mean of shape ``(D_m,)``, reshaped to
            ``(1, D_m)``. Broadcasts uniformly across all samples.
            This is the only branch exercised when ``G = 1``.

        ``data_mean.ndim == 2``  *(per-group per-view centering)*
            Per-(group, feature) means of shape ``(G, D_m)`` produced
            by :class:`MultiviewDataset` when ``center_groups=True``
            and ``G > 1``. We expand to ``(N, D_m)`` via
            ``data_mean[group_ix, :]`` so each sample is un-centred
            with **its own group's** mean. Without this expansion the
            per-`(g, m, k)` R² diagnostic — and therefore the pruning
            rule and the η-diagnostic regression test — would silently
            return wrong values: the previous ``reshape(1, -1)`` would
            flatten the ``(G, D_m)`` array to ``(1, G * D_m)``, which
            broadcasts incorrectly against ``(N, D_m)``.
        """
        if self.data_mean is None:
            Y_raw = self.data
            mu = np.nanmean(Y_raw, axis=0, keepdims=True)
        elif self.data_mean.ndim == 2:
            # Per-group means: expand (G, D_m) -> (N, D_m) via group_ix
            # so each sample is un-centred with its own group's mean.
            mu = self.data_mean[self.group_ix, :]
            Y_raw = self.data + mu
        else:
            mu = self.data_mean.reshape(1, -1)
            Y_raw = self.data + mu
        return Y_raw, mu


__all__ = ["Observations"]
