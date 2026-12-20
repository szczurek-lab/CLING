"""Fixed-rank CAVI sweeps used by the controlled CLING runs.

Only the order of reductions and the timing of cache refreshes change. No
observations or factors are dropped. The observations and their masks must
remain fixed for the lifetime of an engine.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..model import CLINGModel
from ..model_ard import CLINGModelARD
from ..model_mgp import CLINGModelMGP
from ..utils import EPS, R2_EPS


class _Block(NamedTuple):
    """Features of one view observed on exactly the same rows."""

    view: int
    columns: slice | np.ndarray
    rows: slice | np.ndarray
    data: np.ndarray
    sum_squares: np.ndarray
    groups: np.ndarray


def _partition(model, limit=16):
    """Find repeated column and row masks, or decline an expensive partition."""
    masks = []
    for view, obs in enumerate(model.observations):
        keys = np.packbits(obs.mask.astype(bool), axis=0).T
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        if len(first) > limit or len(masks) + len(first) > 2 * limit:
            return None
        for i, d in enumerate(first):
            masks.append((view, np.flatnonzero(inverse == i), obs.mask[:, d].astype(bool)))

    rows = np.column_stack([mask for _, _, mask in masks])
    patterns, inverse = np.unique(rows, axis=0, return_inverse=True)
    if len(patterns) > limit:
        return None
    groups = [np.flatnonzero(inverse == i) for i in range(len(patterns))]
    blocks = []
    for i, (view, cols, mask) in enumerate(masks):
        y = model.observations[view].Y
        ix = np.flatnonzero(mask)
        if not len(ix):
            return None
        if len(cols) == y.shape[1]:
            cols = slice(None)
        if len(ix) == model.N:
            ix = slice(None)
        if isinstance(ix, slice) or isinstance(cols, slice):
            data = np.ascontiguousarray(y[ix, cols])
        else:
            data = np.ascontiguousarray(y[np.ix_(ix, cols)])
        if not np.isfinite(data).all():
            return None
        yy = np.einsum("ij,ij->j", data, data)
        blocks.append(_Block(view, cols, ix, data, yy, np.flatnonzero(patterns[:, i])))
    return groups, blocks


def _update_scores(z, rhs, gram, precision):
    """Gauss-Seidel update in factor order, conditional on the old loadings."""
    np.fill_diagonal(gram, 0.0)
    variance = 1.0 / np.maximum(precision, EPS)
    for k in range(z.shape[1]):
        z[:, k] = (rhs[:, k] - z @ gram[:, k]) * variance[k]
    return variance


class Fast:
    """Run fixed-rank sweeps, with the original model as a safe fallback.

    Use objective() for ELBO checkpoints and finish() before accessing cached
    predictions, pruning, or returning to ordinary model updates. In between
    checkpoints only the moments used by the next sweep are needed.
    """

    def __init__(self, model):
        self.model = model
        self.k = model.K
        self.mode = "original"
        self.slow_columns = 0
        self._pending_moments = False
        self._pending_predictions = False
        self._rhs = []
        # Check exact types. A subclass may override the update equations.
        if type(model) not in (CLINGModel, CLINGModelARD, CLINGModelMGP):
            return
        if model.G != 1 or self.k**2 > model.N * max(model.D):
            return
        if model._complete_single_group:
            self.mode = "complete"
            self._yy = [np.einsum("ij,ij->j", o.Y, o.Y) for o in model.observations]
        else:
            partition = _partition(model)
            if partition is not None:
                self._groups, self._blocks = partition
                self.mode = "pattern"

    def step(self) -> None:
        """Perform one sweep in the order eta, Z, W, tau, alpha, phi, delta."""
        model = self.model
        if model.K != self.k:
            raise ValueError("Accelerated sweeps require a fixed rank")
        if self.mode == "original":
            model.update_step()
            return

        model._sweep_eta()
        if self.mode == "complete":
            self._complete()
        else:
            self._pattern()
        for noise in model.tau:
            noise.vi_b = noise.b0 + noise.residual_squared_half
            noise._refresh_moments()

        if self.mode == "complete" and type(model) is not CLINGModelARD:
            # Alpha shapes are constant at fixed rank. Compute the means
            # now and defer log/inverse moments until an ELBO checkpoint.
            for a in model.alpha:
                rate = a._rate_offset() + 0.5 * (a.delta.E_gamma[None, :] * a.loadings.E_w_squared)
                a.vi_b = np.maximum(rate, EPS)
                a.E_alpha = a.vi_a / a.vi_b
            if type(model) is CLINGModel:
                for p in model.phi:
                    p.vi_a_phi.fill(p.a_phi + p.alpha.a_alpha)
                    p.vi_b_phi = np.maximum(p.b_phi + p.b_alpha * p.alpha.E_alpha, EPS)
                    p.E_phi = p.vi_a_phi / p.vi_b_phi
            self._pending_moments = True
        else:
            for a in model.alpha:
                a.update()
            if type(model) is CLINGModel:
                for p in model.phi:
                    p.update()
        if type(model) is CLINGModelARD:
            model.delta.update()
        else:
            for delta in model.delta:
                delta.update()
        self._pending_predictions = True

    def _complete(self) -> None:
        model = self.model
        factors = model.factors
        z = factors.vi_mu
        rhs = np.zeros_like(z)
        gram = np.zeros((self.k, self.k))
        precision = model.eta.E_eta[0].copy() if model.eta is not None else np.ones(self.k)
        for obs, w, noise in zip(model.observations, model.loadings, model.tau):
            weighted = noise.E_tau[0, :, None] * w.E_w
            rhs += obs.Y @ weighted
            gram += w.E_w.T @ weighted
            precision += noise.E_tau[0] @ w.E_w_squared
        factors.vi_var[:] = _update_scores(z, rhs, gram, precision)
        factors._refresh_moments()

        # All features share the same sufficient statistics for Z.
        gram = z.T @ z
        self._zdiag = gram.diagonal().copy()
        second = factors.E_z_squared.sum(axis=0)
        varsum = factors.vi_var.sum(axis=0)
        self._rhs = []
        for obs, w, noise, yy in zip(model.observations, model.loadings, model.tau, self._yy):
            prior = w.alpha.E_alpha_full() * w.delta.E_gamma
            variance, residual, cross = self._update_loadings(
                obs.Y, yy, z, gram, second, varsum, w.vi_mu, noise.E_tau[0], prior
            )
            w.vi_var[:] = variance
            w._refresh_moments()
            noise.residual_squared_half[0] = residual
            self._rhs.append(cross)

    def _pattern(self) -> None:
        model = self.model
        factors = model.factors
        z = factors.vi_mu
        rhs = np.zeros_like(z)
        gram = np.zeros((len(self._groups), self.k, self.k))
        precision = np.ones((len(self._groups), self.k))
        if model.eta is not None:
            precision[:] = model.eta.E_eta[0]
        for view, cols, rows, y, _, groups in self._blocks:
            w = model.loadings[view]
            tau = model.tau[view].E_tau[0, cols]
            weighted = w.E_w[cols] * tau[:, None]
            rhs[rows] += y @ weighted
            gram[groups] += w.E_w[cols].T @ weighted
            precision[groups] += tau @ w.E_w_squared[cols]
        # Rows are independent given W. Within each group, every row
        # has the same observed features and hence the same Gram matrix.
        for rows, g, prec in zip(self._groups, gram, precision):
            scores = z[rows]
            factors.vi_var[rows] = _update_scores(scores, rhs[rows], g, prec)
            z[rows] = scores
        factors._refresh_moments()

        prior = [w.alpha.E_alpha_full() * w.delta.E_gamma for w in model.loadings]
        for view, cols, rows, y, yy, _ in self._blocks:
            w, noise = model.loadings[view], model.tau[view]
            scores = z[rows]
            means = w.vi_mu[cols]
            variance, residual, _ = self._update_loadings(
                y,
                yy,
                scores,
                scores.T @ scores,
                factors.E_z_squared[rows].sum(axis=0),
                factors.vi_var[rows].sum(axis=0),
                means,
                noise.E_tau[0, cols],
                prior[view][cols],
            )
            w.vi_mu[cols] = means
            w.vi_var[cols] = variance
            noise.residual_squared_half[0, cols] = residual
        for w in model.loadings:
            w._refresh_moments()

    def _update_loadings(self, y, yy, z, gram, second, varsum, w, tau, prior):
        """Update loading means in place and compute half the expected squared error."""
        diag = gram.diagonal().copy()
        np.fill_diagonal(gram, 0.0)
        rhs = y.T @ z
        precision = tau[:, None] * second
        precision += prior
        np.maximum(precision, EPS, out=precision)
        for k in range(self.k):
            w[:, k] = tau * (rhs[:, k] - w @ gram[:, k]) / precision[:, k]
        variance = np.maximum(1.0 / precision, EPS)

        # Reuse Y'Z and Z'Z. If subtraction loses precision, compute the
        # differences directly for just the affected columns.
        np.fill_diagonal(gram, diag)
        cross = np.einsum("ij,ij->i", w, rhs)
        pred = np.einsum("ij,ij->i", w, w @ gram)
        err = yy - 2.0 * cross + pred
        bad = err <= 1e-7 * (yy + np.abs(pred) + 2.0 * np.abs(cross))
        if bad.any():
            self.slow_columns += int(bad.sum())
            direct = y[:, bad] - z @ w[bad].T
            err[bad] = np.einsum("ij,ij->j", direct, direct)
        # E[Z²] includes Var(Z), so Var(W) Var(Z) enters exactly once.
        expected = err + variance @ second + (w * w) @ varsum
        if (expected < 0).any() or not np.isfinite(expected).all():
            raise FloatingPointError("Invalid expected squared residual")
        return variance, 0.5 * expected, rhs

    def objective(self) -> float:
        """Refresh deferred moments and compute the full model ELBO."""
        model = self.model
        if self._pending_moments:
            for a in model.alpha:
                a._refresh_moments()
            if type(model) is CLINGModel:
                for p in model.phi:
                    p._refresh_moments()
            self._pending_moments = False
        value = float(model.compute_elbo())
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite ELBO")
        return value

    def r2(self) -> np.ndarray:
        """Return single-factor explained variance for each view, shape (K, M)."""
        model = self.model
        if (
            not self._rhs
            or model.dataset.scale_views
            or any(o.data_mean is None for o in model.observations)
        ):
            return model.variance_explained_per_factor_view()
        result = np.zeros((self.k, model.M))
        for i, (w, rhs, yy) in enumerate(zip(model.loadings, self._rhs, self._yy)):
            u = w.E_w
            gain = 2.0 * np.sum(u * rhs, axis=0) - self._zdiag * np.sum(u * u, axis=0)
            result[:, i] = gain / (yy.sum() + R2_EPS)
        # Avoid different retention decisions from roundoff near 1%.
        if np.any(np.abs(result - 0.01) < 1e-9):
            return model.variance_explained_per_factor_view()
        return np.clip(result, 0.0, 1.0)

    def finish(self) -> None:
        """Restore prediction and residual caches, including after an ELBO checkpoint."""
        if not self._pending_predictions:
            return
        if self._pending_moments:
            self.objective()
        model = self.model
        model._refresh_y_hat_moments_all()
        if self.mode == "complete":
            for obs, w in zip(model.observations, model.loadings):
                np.subtract(obs.Y, w.E_y_hat, out=obs.residual_mean)
        else:
            model._refresh_residual_cache()
        self._pending_predictions = False
        self._rhs = []
