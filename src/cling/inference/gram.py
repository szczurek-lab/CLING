"""Compact CAVI sweeps for tall, fully observed inputs.

For B = [Y, Z_initial] and H = B.T @ B, store Z = B @ C. Complete
observations and a common group make the score variance independent of
the nucleus. No inverse of H is required. Keep all K factors throughout.
"""

import numpy as np
from scipy.linalg.blas import dtrsm

from ..model import CLINGModel
from ..utils import EPS, R2_EPS


def _cross(h, c):
    """Skip exactly zero columns and scale tiny ones by powers of two."""
    maxima = np.max(abs(c), axis=0)
    if not np.isfinite(maxima).all():
        raise ArithmeticError("Nonfinite coefficient")
    active = maxima != 0
    if not active.any():
        return np.zeros_like(c)
    cols = np.flatnonzero(active)
    j = cols.size
    subset = c[:, :j] if cols[-1] == j - 1 else c[:, cols]
    small = maxima[cols] < 2.0**-480
    if small.any():
        subset = subset.copy(order="F")
        subset[:, small] *= 2.0**512
    out = h @ subset
    if small.any():
        out[:, small] *= 2.0**-512
    if j == c.shape[1]:
        return out
    result = np.zeros_like(c)
    result[:, cols] = out
    return result


class GramSweep:
    """Materialize scores for each checkpoint and refresh caches at the end."""

    def __init__(self, m):
        if not isinstance(m, CLINGModel) or not m._complete_single_group or m.eta is not None:
            raise ValueError("Requires a complete, standard CLING model without score ARD")
        self.mode = "complete"
        self.form = "gram"
        self.m = m
        self.k = m.K
        self.yy = [np.einsum("ij,ij->j", o.Y, o.Y) for o in m.observations]
        self.rhs = []
        self.dirty = False
        self.n = len(m.factors.vi_mu)
        self.d = d = sum(w.vi_mu.shape[0] for w in m.loadings)
        if self.n <= d + self.k:
            raise ValueError("This solver only targets tall data")
        block = np.empty((self.n, d + self.k), dtype=np.float64, order="F")
        ix = 0
        self.ranges = []
        for o in m.observations:
            sl = slice(ix, ix + o.Y.shape[1])
            block[:, sl] = o.Y
            self.ranges.append(sl)
            ix = sl.stop
        block[:, d:] = m.factors.vi_mu
        if not np.isfinite(block).all():
            raise ValueError("Invalid input")

        self.basis = block
        self.H = block.T @ block
        self.c = np.zeros((d + self.k, self.k))
        np.fill_diagonal(self.c[d:], 1.0)
        self.vz = np.ones(self.k)
        self.pending = False
        self.min_active = self.k

    def sync(self):
        if self.pending:
            f = self.m.factors
            f.vi_mu[:] = self.basis @ self.c
            f.vi_var[:] = self.vz
            f._refresh_moments()
            self.pending = False

    def objective(self):
        self.sync()
        m = self.m
        # Only the means of alpha and phi enter the sweeps. Refresh their
        # logarithmic moments when the ELBO needs them.
        if self.dirty:
            for a in m.alpha:
                a._refresh_moments()
            for p in m.phi:
                p._refresh_moments()
            self.dirty = False
        value = float(m.compute_elbo())
        if not np.isfinite(value):
            raise FloatingPointError("Invalid objective")
        return value

    def r2(self):
        self.sync()
        m = self.m
        if not self.rhs:
            return m.variance_explained_per_factor_view()
        r = np.zeros((self.k, m.M))
        for i, (w, A, yy) in enumerate(zip(m.loadings, self.rhs, self.yy)):
            u = w.E_w
            r[:, i] = (2.0 * np.sum(u * A, axis=0) - self.gdiag * np.sum(u * u, axis=0)) / (
                yy.sum() + R2_EPS
            )
        if np.any(np.abs(r - 0.01) < 1.0e-9):
            return m.variance_explained_per_factor_view()
        return np.clip(r, 0.0, 1.0)

    def finish(self):
        self.sync()
        if self.dirty:
            self.objective()
        self.m._refresh_y_hat_moments_all()
        for o, w in zip(self.m.observations, self.m.loadings):
            np.subtract(o.Y, w.E_y_hat, out=o.residual_mean)

    def step(self):
        m = self.m
        k = self.k
        d = self.d
        if m.K != k:
            raise ValueError("Requires fixed K")
        gram = np.zeros((k, k))
        prec = np.ones(k)
        wt = np.empty((d, k), order="F")
        for sl, w, t in zip(self.ranges, m.loadings, m.tau):
            b = t.E_tau[0]
            np.multiply(b[:, None], w.E_w, out=wt[sl])
            gram += w.E_w.T @ wt[sl]
            prec += b @ w.E_w_squared
        np.maximum(prec, EPS, out=prec)
        active = np.any(wt != 0.0, axis=0)
        self.min_active = min(self.min_active, int(active.sum()))
        rhs = -(self.c @ np.tril(gram, -1))

        rhs[:d] += wt
        np.fill_diagonal(gram, prec)
        # One right triangular solve is the same forward substitution as the column sweep.
        self.c = dtrsm(1.0, gram, np.asfortranarray(rhs), side=1, lower=0, overwrite_b=1)
        self.vz = np.maximum(1.0 / prec, EPS)
        self.pending = True

        # H C contains Y.T Z in the first d rows. The score covariance
        # contribution to E[Z.T Z] still comes from all n original rows.
        HC = _cross(self.H, self.c)
        A = HC[:d]
        G = self.c.T @ HC
        self.gdiag = G.diagonal().copy()
        varsum = self.n * self.vz
        e2 = self.gdiag + varsum
        self.rhs = []
        for sl, o, w, t, yy in zip(self.ranges, m.observations, m.loadings, m.tau, self.yy):
            np.fill_diagonal(G, 0.0)
            a = A[sl]
            self.rhs.append(a)
            b = t.E_tau[0]
            p = b[:, None] * e2
            p += w.alpha.E_alpha_full() * w.delta.E_gamma
            np.maximum(p, EPS, out=p)
            u = w.vi_mu
            for j in range(k):
                u[:, j] = b * (a[:, j] - u @ G[:, j]) / p[:, j]
            w.vi_var[:] = 1.0 / p
            w._refresh_moments()
            np.fill_diagonal(G, self.gdiag)
            cross = np.einsum("ij,ij->i", u, a)
            pred = np.einsum("ij,ij->i", u, u @ G)
            err = yy - 2.0 * cross + pred
            bad = err <= 1e-7 * (yy + abs(pred) + 2.0 * abs(cross))
            if bad.any():
                # Evaluate the residual directly when subtraction nearly cancels.
                self.sync()
                direct = o.Y[:, bad] - m.factors.vi_mu @ u[bad].T
                err[bad] = np.einsum("ij,ij->j", direct, direct)
            expected = err + w.vi_var @ e2 + (u * u) @ varsum
            if (expected < 0).any() or not np.isfinite(expected).all():
                raise FloatingPointError("Invalid residual")
            t.residual_squared_half[0] = 0.5 * expected
        for t in m.tau:
            t.vi_b = t.b0 + t.residual_squared_half
            t._refresh_moments()
        for a in m.alpha:
            a.vi_b = np.maximum(
                a._rate_offset() + 0.5 * (a.delta.E_gamma[None, :] * a.loadings.E_w_squared), EPS
            )
            a.E_alpha = a.vi_a / a.vi_b
        for p in m.phi:
            p.vi_a_phi.fill(p.a_phi + p.alpha.a_alpha)
            p.vi_b_phi = np.maximum(p.b_phi + p.b_alpha * p.alpha.E_alpha, EPS)
            p.E_phi = p.vi_a_phi / p.vi_b_phi
        for delta in m.delta:
            delta.update()
        self.dirty = True
