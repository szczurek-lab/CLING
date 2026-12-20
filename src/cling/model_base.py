"""Shared base class for the CLING model variants.

The four variants (main, MGP, ARD, PhiDK) share the same Z / W / Y / Tau
update machinery, the same factor-pruning logic, and the same
variance-explained diagnostics. They differ only in how the local
precision and shrinkage nodes (alpha, phi, delta) are structured. This
base class implements the shared logic; each subclass overrides
``update_step``, ``compute_elbo``, and ``_prune_factor_nodes`` to wire
in the variant-specific nodes.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .config import CLINGHyperparameters
from .data import MultiviewDataset
from .nodes import Eta, Factors, Loadings, Observations, Tau
from .utils import EPS, R2_EPS


class _CLINGModelBase:
    """Common machinery for CLING model variants."""

    factors: Factors
    observations: List[Observations]
    loadings: List[Loadings]
    tau: List[Tau]
    eta: Optional[Eta]

    def __init__(
        self,
        dataset: MultiviewDataset,
        K: int,
        hp: CLINGHyperparameters,
        factors: Factors,
        observations: List[Observations],
        loadings: List[Loadings],
        tau: List[Tau],
        eta: Optional[Eta] = None,
    ):
        self.dataset = dataset
        self.K = int(K)
        self.hp = hp
        self.factors = factors
        self.observations = observations
        self.loadings = loadings
        self.tau = tau
        self.eta = eta
        # Avoid a K x K allocation when a caller supplies a substantially
        # overcomplete random initialization for a small matrix.
        self._complete_single_group = (
            dataset.G == 1 and K * K <= dataset.N * max(dataset.D)
            and all(obs.mask.all() for obs in observations)
        )

        # Sweep-level caches; populated by :meth:`_cache_sweep_arrays`
        # at the top of each :meth:`update_step` (after the optional
        # η update, before the Z / W sweeps).
        self._mask_tau: List[np.ndarray] = []
        self._eta_expanded: Optional[np.ndarray] = None

    # --- size properties ----------------------------------------------
    @property
    def N(self) -> int:
        return self.dataset.N

    @property
    def M(self) -> int:
        return self.dataset.M

    @property
    def D(self) -> List[int]:
        return self.dataset.D

    @property
    def G(self) -> int:
        return self.dataset.G

    # --- subclass hooks -----------------------------------------------
    def _wire(self) -> None:
        """Connect every node to its Markov blanket. Subclasses override."""
        raise NotImplementedError

    def update_step(self) -> None:
        """Run one CAVI sweep. Subclasses override."""
        raise NotImplementedError

    def compute_elbo(self) -> float:
        """Return the ELBO under the current variational parameters."""
        raise NotImplementedError

    def _prune_factor_nodes(self, active_mask: np.ndarray) -> None:
        """Prune variant-specific factor-indexed nodes (alpha, phi, delta)."""
        raise NotImplementedError

    # --- η helper -----------------------------------------------------
    def _sweep_eta(self) -> None:
        """Update q(η) when wired; otherwise a no-op.

        Must run *before* :meth:`_cache_sweep_arrays` so the cached
        ``_eta_expanded`` reflects the just-updated η. Otherwise Z
        would consume an η that is one CAVI step out of date.
        """
        if self.eta is not None:
            self.eta.update()

    # --- sweep-level caching ------------------------------------------
    def _cache_sweep_arrays(self) -> None:
        """Populate the sweep-level caches read by Z and W's update_k.

        Two arrays are refreshed once per CAVI iteration:

        * ``self._mask_tau[m] = observations[m].mask * tau[m].E_tau_expanded()``
          of shape ``(N, D_m)`` for each view ``m``. The mask is folded
          in once so the four sites that consume τ in the Z / W updates
          (Z data-precision, Z numerator, W data-precision, W numerator)
          read a single pre-masked array, eliminating the bug surface
          of "forgetting the mask at one site".
        * ``self._eta_expanded = eta.E_eta_expanded()`` of shape
          ``(N, K)`` when η is wired, ``None`` otherwise.

        The caches are then pushed to the consuming nodes so their
        per-column updates read constant-cost attributes instead of
        re-expanding per call. With ``K`` columns and ``M`` views, this
        saves ``K * M`` recomputations of ``mask * τ_expanded`` per
        sweep relative to the inline form (which is what we had through
        step 2). The arithmetic value is unchanged — τ does not update
        within a Z or W sweep — so this is a pure performance refactor.

        Sweep order: ``_sweep_eta`` must run before this method so the
        cached ``_eta_expanded`` is fresh.
        """
        self._mask_tau = [
            obs.mask * tau.E_tau_expanded()
            for obs, tau in zip(self.observations, self.tau)
        ]
        self._eta_expanded = (
            self.eta.E_eta_expanded() if self.eta is not None else None
        )
        # Push to consuming nodes for in-loop access.
        self.factors._mask_tau = self._mask_tau
        self.factors._eta_expanded = self._eta_expanded
        for m in range(self.M):
            self.loadings[m]._mask_tau = self._mask_tau[m]

    # --- residual cache management ------------------------------------
    def _refresh_residual_cache(self) -> None:
        """Recompute every view's mean-residual cache from scratch.

        Each :class:`Observations` node holds a cached residual
        ``R_m = mask * (Y - Z W^T)`` used by :meth:`Factors.update_k`
        and :meth:`Loadings.update_k` for their rank-1 inner-loop
        optimisation. The cache is correct as long as Z and W are not
        replaced en bloc. It must therefore be rebuilt:

        * after the model is first wired (so the very first update_step
          reads valid data), and
        * after every pruning event (since pruning changes ``K`` and the
          latent block).

        Cost: one ``(N, D_m)`` matmul per view.
        """
        Z = self.factors.E_z
        for m in range(self.M):
            Wm = self.loadings[m].E_w
            self.observations[m].refresh_residual_mean(Z, Wm)

    # --- shared Z / W sweeps ------------------------------------------
    def _sweep_latents(self) -> None:
        """Update Z then W, retaining the posterior from each earlier column."""
        if self._complete_single_group:
            self._sweep_complete()
        else:
            self._cache_sweep_arrays()
            self._sweep_factors()
            self._sweep_loadings()
        self._refresh_y_hat_moments_all()
        if self._complete_single_group:
            # Keep the residual available to callers of the single-node updates.
            for obs, loading in zip(self.observations, self.loadings):
                np.subtract(obs.Y, loading.E_y_hat, out=obs.residual_mean)

    def _sweep_complete(self) -> None:
        """Use sufficient statistics shared by all rows of a fully observed group.

        For column k the likelihood numerator is Y T w[k] minus the
        contributions of the other factors, where T is diagonal noise
        precision. Holding W and T fixed over the Z sweep gives a K x K
        Gram matrix. Zeroing its diagonal removes the current column.
        Symmetrically, Z and T stay fixed during the W sweep.
        """
        factors = self.factors
        z = factors.vi_mu
        rhs = np.zeros((self.N, self.K))
        gram = np.zeros((self.K, self.K))
        precision = (self.eta.E_eta[0].copy() if self.eta is not None
                     else np.ones(self.K))
        for obs, loading, noise in zip(self.observations, self.loadings, self.tau):
            weighted_w = noise.E_tau[0, :, None] * loading.E_w
            rhs += obs.Y @ weighted_w
            gram += loading.E_w.T @ weighted_w
            precision += noise.E_tau[0] @ loading.E_w_squared
        np.fill_diagonal(gram, 0.0)
        variance = 1.0 / np.maximum(precision, EPS)
        for k in range(self.K):
            z[:, k] = (rhs[:, k] - z @ gram[:, k]) * variance[k]
        factors.vi_var[:] = variance
        factors._refresh_moments()

        gram = z.T @ z
        np.fill_diagonal(gram, 0.0)
        z_second = factors.E_z_squared.sum(axis=0)
        for obs, loading, noise in zip(self.observations, self.loadings, self.tau):
            rhs = obs.Y.T @ z
            tau = noise.E_tau[0]
            precision = tau[:, None] * z_second
            precision += loading.alpha.E_alpha_full() * loading.delta.E_gamma
            np.maximum(precision, EPS, out=precision)
            w = loading.vi_mu
            for k in range(self.K):
                w[:, k] = tau * (rhs[:, k] - w @ gram[:, k]) / precision[:, k]
            loading.vi_var[:] = 1.0 / precision
            loading._refresh_moments()

    def _sweep_factors(self) -> None:
        """Sweep every column of Z.

        Each :meth:`Factors.update_k` call reads the residual cache and
        the sweep-level ``_mask_tau`` / ``_eta_expanded`` caches, then
        applies a rank-1 delta after the column is updated so the
        residual cache is fresh for the next column. The y-hat second
        moments needed for τ are deferred to
        :meth:`_refresh_y_hat_moments_all` at the end of the Z + W sweep.
        """
        for k in range(self.K):
            self.factors.update_k(k)

    def _sweep_loadings(self) -> None:
        """Sweep every column of W for every view.

        Each :meth:`Loadings.update_k` call reads the residual cache and
        its view's ``_mask_tau`` cache, then applies a rank-1 delta.
        Y-hat second moments are refreshed once at the end of the sweep.
        """
        for k in range(self.K):
            for m in range(self.M):
                self.loadings[m].update_k(k)

    def _refresh_y_hat_moments_all(self) -> None:
        """Recompute ``E[Y_hat]`` and ``E[Y_hat^2]`` for every view.

        Called once per CAVI iteration after the Z + W sweeps and
        before tau is updated. The second-moment formula involves
        variances of the latent posterior and has no clean rank-1
        form, so we pay one full matmul per view here instead of K
        matmuls inside the per-column sweep.
        """
        for m in range(self.M):
            self.loadings[m].refresh_y_hat_moments()

    def _sweep_tau(self) -> None:
        """Update tau for every view.

        ``Tau.update`` internally calls ``refresh_residual`` which reads
        ``loadings.E_y_hat`` / ``E_y_hat_squared`` — callers must ensure
        :meth:`_refresh_y_hat_moments_all` has been called first.
        """
        for m in range(self.M):
            self.tau[m].update()

    # --- shared pruning -----------------------------------------------
    def prune(self, active_mask: np.ndarray) -> None:
        """Restrict every factor-indexed node to columns selected by the mask.

        After pruning, every cache that depends on ``K`` is stale:
        the residual cache, the y-hat second moments, and the
        sweep-level ``_mask_tau`` / ``_eta_expanded`` caches. The first
        two are rebuilt from scratch before we return; the sweep-level
        caches are refilled by the next ``update_step``'s
        :meth:`_cache_sweep_arrays` call. ``Tau`` is given a chance to
        re-derive its per-feature residual sum so the next ELBO call
        sees a consistent state.
        """
        if active_mask.sum() == self.K:
            return
        self.factors.prune(active_mask)
        for m in range(self.M):
            self.loadings[m].prune(active_mask)
        self._prune_factor_nodes(active_mask)
        if self.eta is not None:
            self.eta.prune(active_mask)
        self.K = int(active_mask.sum())
        self._wire()
        # _wire's set_neighbours calls already refresh y_hat_moments via
        # Loadings.set_neighbours, so we don't double-call it here.
        self._refresh_residual_cache()
        for m in range(self.M):
            self.tau[m].refresh_residual()

    # --- variance explained -------------------------------------------
    @staticmethod
    def _nansumsq(A: np.ndarray) -> float:
        return float(np.nansum(A * A))

    def variance_explained_per_view(self) -> np.ndarray:
        """Per-view R^2 of the full reconstruction Y_hat = Z W^T."""
        R2m = np.zeros(self.M)
        Z = self.factors.E_z
        for m in range(self.M):
            Y_raw, mu = self.observations[m].get_raw_and_mean()
            Yc = Y_raw - mu
            mask = self.observations[m].mask
            Wm = self.loadings[m].E_w
            recon = Z @ Wm.T
            ss_res = self._nansumsq((Yc - recon) * mask)
            ss_tot = self._nansumsq(Yc * mask)
            R2m[m] = 1.0 - ss_res / (ss_tot + R2_EPS) if ss_tot > 0 else 0.0
        return np.clip(R2m, 0.0, 1.0)

    def _per_view_gain_and_denom(self, m: int) -> Tuple[np.ndarray, float]:
        """Vectorised per-factor explained sum of squares and total denominator for view m.

        Computes, for each ``k = 0, ..., K-1``, the sum of squares that
        factor ``k`` explains on its own (the single-factor fit of
        Appendix A.5, the convention MOFA uses):

            gain[k] = sum_{n, d} mask[n, d] * (
                        Y_c^2 - (Y_c - z_k w_k^T)^2
                     )

        Expanding the square, with ``Y_m = mask * Y_c``,

            gain_term1[k] = 2 z_k^T Y_m w_k = 2 * ((Z.T @ Y_m) * W.T).sum(axis=1)

            gain_term2[k] = sum_{n, d} mask[n, d] z_k[n]^2 w_k[d]^2
                          = ((Z**2) * (mask @ W**2)).sum(axis=0)

        and ``gain = gain_term1 - gain_term2``. Three BLAS matmuls per view
        replace K Python-level outer products.

        Also returns the per-view denominator ``sum(mask * Y_c^2)`` so
        callers can compute either per-(factor, view) ratios or pooled
        per-factor ratios without recomputation.
        """
        Z = self.factors.E_z
        Y_raw, mu = self.observations[m].get_raw_and_mean()
        # Yc may contain NaN at masked positions; replace with 0 so the
        # downstream matmuls don't propagate NaN. Multiplying by mask
        # would still leave NaN (NaN * 0 = NaN under IEEE), so we
        # explicitly clean the array up front.
        Yc = np.nan_to_num(Y_raw - mu, nan=0.0)
        mask = self.observations[m].mask
        Wm = self.loadings[m].E_w

        Yc_masked = Yc * mask
        denom = float(np.sum(Yc_masked * Yc_masked))
        if denom <= 0:
            return np.zeros(self.K), 0.0

        ZtY = Z.T @ Yc_masked                           # (K, D_m)
        gain_term1 = 2.0 * (ZtY * Wm.T).sum(axis=1)     # (K,)

        W_sq = Wm * Wm                                  # (D_m, K)
        mask_W_sq = mask @ W_sq                         # (N, K)
        gain_term2 = ((Z * Z) * mask_W_sq).sum(axis=0)  # (K,)

        return gain_term1 - gain_term2, denom

    def _per_view_gain_and_denom_per_group(
        self, m: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Per-(factor, group) explained sum of squares and per-group denominator for view m.

        Same arithmetic as :meth:`_per_view_gain_and_denom` but restricted
        to the rows of each group separately. Returns

        * ``gain_kg``  of shape ``(K, G)`` — sum of squares explained by
          each factor on its own, computed over the samples in each group.
        * ``denom_g`` of shape ``(G,)`` — per-group total variance
          ``sum_{n ∈ g, d} mask[n, d] * Y_c[n, d]^2``.

        Sums in CAVI's variance-explained derivation decompose
        additively over disjoint sets of samples; per-group totals
        therefore re-aggregate to the global totals via
        ``gain_kg.sum(axis=1)`` and ``denom_g.sum()``.

        G == 1 fast path
        ----------------
        At ``G = 1`` every sample is in the single group, so the
        per-group sums equal the global sums. We delegate to the
        existing :meth:`_per_view_gain_and_denom` and reshape its
        output. This is **not** just an optimisation — it guarantees
        bit-identical arithmetic to the pre-grouping code path on
        single-group runs (no fancy-indexing copy of Z, no different
        BLAS dispatch from sliced arrays), which is what preserves
        the 24/24 snapshot equivalence tests.
        """
        if self.G == 1:
            # Bit-identical reuse of the single-group code path.
            gain_k, denom = self._per_view_gain_and_denom(m)
            return gain_k[:, None], np.array([denom], dtype=float)

        Z = self.factors.E_z
        Y_raw, mu = self.observations[m].get_raw_and_mean()
        Yc = np.nan_to_num(Y_raw - mu, nan=0.0)
        mask = self.observations[m].mask
        Wm = self.loadings[m].E_w
        W_sq = Wm * Wm                                          # (D_m, K)

        gain_kg = np.zeros((self.K, self.G))
        denom_g = np.zeros(self.G)
        for g in range(self.G):
            rows = self.dataset.group_member_indices[g]
            if rows.size == 0:
                continue
            Z_g = Z[rows]                                        # (N_g, K)
            Yc_g = Yc[rows]                                      # (N_g, D_m)
            mask_g = mask[rows]                                  # (N_g, D_m)

            Yc_masked_g = Yc_g * mask_g
            d_g = float(np.sum(Yc_masked_g * Yc_masked_g))
            if d_g <= 0:
                continue
            denom_g[g] = d_g

            ZtY_g = Z_g.T @ Yc_masked_g                          # (K, D_m)
            gain_term1 = 2.0 * (ZtY_g * Wm.T).sum(axis=1)        # (K,)

            mask_W_sq_g = mask_g @ W_sq                          # (N_g, K)
            gain_term2 = ((Z_g * Z_g) * mask_W_sq_g).sum(axis=0)  # (K,)

            gain_kg[:, g] = gain_term1 - gain_term2

        return gain_kg, denom_g

    def variance_explained_per_factor(self) -> np.ndarray:
        """Per-factor R^2 marginalised across views."""
        gain_total = np.zeros(self.K)
        denom_total = 0.0
        for m in range(self.M):
            gain, denom = self._per_view_gain_and_denom(m)
            gain_total += gain
            denom_total += denom
        if denom_total <= 0:
            return np.zeros(self.K)
        return np.clip(gain_total / (denom_total + R2_EPS), 0.0, 1.0)

    def variance_explained_per_factor_view(self) -> np.ndarray:
        """Per-(factor, view) R^2 matrix of shape ``(K, M)``."""
        R2_km = np.zeros((self.K, self.M))
        for m in range(self.M):
            gain, denom = self._per_view_gain_and_denom(m)
            if denom <= 0:
                continue
            R2_km[:, m] = gain / (denom + R2_EPS)
        return np.clip(R2_km, 0.0, 1.0)

    def variance_explained_per_factor_view_group(self) -> np.ndarray:
        """Per-(factor, group, view) R^2 array of shape ``(K, G, M)``.

        For each ``(k, g, m)`` cell, ``R²[k, g, m]`` is the fraction of
        view ``m``'s total variance *within group g* that factor ``k``
        explains on its own (Appendix A.5):

            R²[k, g, m] = gain[k, g, m] / (Σ_{n ∈ g, d} mask[n, d] * Y_c[n, d]²)

        This is the natural per-group analogue of
        :meth:`variance_explained_per_factor_view`. The pruning rule
        consumes it to make "active in at least one (group, view)
        cell" the survival criterion, which is the MOFA+-aligned
        semantics for grouped factor analysis.

        At ``G = 1`` the result satisfies
        ``R2_kgm[:, 0, :] == variance_explained_per_factor_view()``
        bit-identically — see the note on the ``G == 1`` fast path
        in :meth:`_per_view_gain_and_denom_per_group`.
        """
        R2_kgm = np.zeros((self.K, self.G, self.M))
        for m in range(self.M):
            gain_kg, denom_g = self._per_view_gain_and_denom_per_group(m)
            for g in range(self.G):
                if denom_g[g] <= 0:
                    continue
                R2_kgm[:, g, m] = gain_kg[:, g] / (denom_g[g] + R2_EPS)
        return np.clip(R2_kgm, 0.0, 1.0)

    # --- accessors ----------------------------------------------------
    def get_factors(self) -> np.ndarray:
        return self.factors.E_z

    def get_weights(self, view: Optional[int] = None):
        if view is None:
            return [wm.E_w for wm in self.loadings]
        return self.loadings[view].E_w

    def reconstruct(self, view: Optional[int] = None):
        Z = self.factors.E_z
        if view is None:
            return [Z @ wm.E_w.T for wm in self.loadings]
        return Z @ self.loadings[view].E_w.T


__all__ = ["_CLINGModelBase"]
