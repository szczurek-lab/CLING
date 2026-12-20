"""Joint sign alignment and relative changes on observed entries."""

import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def snapshot(model, keep, raw):
    return model.get_factors().copy(), np.vstack(model.get_weights()), keep.copy(), raw.copy()


def unit(X):
    size = np.linalg.norm(X, axis=0)
    return np.divide(X, size, where=size > 0, out=np.zeros_like(X)), bool((size > 0).all())


def _direct_drifts(model, before, after):
    """Compute full and retained residual changes in bounded row blocks."""
    z, w, a, _ = before
    z2, w2, b, _ = after
    scale = full = part = 0.0
    m = 0
    za = z[:, a]
    zb = z2[:, b]
    for o in model.observations:
        d = o.Y.shape[1]
        wx, wy = w[m : m + d], w2[m : m + d]
        m += d
        wa, wb = wx[:, a], wy[:, b]
        for lo in range(0, len(z), 256):
            ix = slice(lo, lo + 256)
            mask = o.mask[ix]
            scale += float(np.sum((mask * o.Y[ix]) ** 2))
            full += float(np.sum((mask * (z[ix] @ wx.T - z2[ix] @ wy.T)) ** 2))
            part += float(np.sum((mask * (za[ix] @ wa.T - zb[ix] @ wb.T)) ** 2))

    if m != len(w) or scale <= 0:
        raise ValueError("Invalid feature count or data norm")
    return math.sqrt(full / scale), math.sqrt(part / scale)


def _norm_sq(x):
    return float(np.einsum("ij,ij->", x, x))


def _qr_drifts(before, after, scale):
    z, w, a, _ = before
    z2, w2, b, _ = after
    # If selections agree, use the product-difference identity. It takes
    # small differences before multiplying and remains exact in real
    # arithmetic even when scores and loadings are highly correlated.
    same = np.array_equal(a, b)
    if same:
        X = np.column_stack((z - z2, z2))
        Y = np.column_stack((w, w - w2))
    else:
        X = np.column_stack((z, -z2))
        Y = np.column_stack((w, w2))
    keep = np.concatenate((a, b))
    # For A=QR, ||A B.T||_F = ||R B.T||_F. Use only R. Selecting columns
    # of A selects columns of R, so both reconstructions share one QR.
    if len(X) > len(Y):
        X, Y = Y, X
    R = np.linalg.qr(X, mode="r")
    full = math.sqrt(_norm_sq(R @ Y.T) / scale)
    part = full if keep.all() else math.sqrt(_norm_sq(R[:, keep] @ Y[:, keep].T) / scale)
    return full, part


def _ambiguous(before, after, scale, drifts):
    # Guard against magnification of roundoff by poorly scaled factors,
    # large cancellations and individual drift values near boundaries.
    size = sum(math.sqrt(_norm_sq(z)) * math.sqrt(_norm_sq(w)) for z, w, *_ in (before, after))
    ratio = size / math.sqrt(scale)
    if not math.isfinite(ratio) or ratio > 100:
        return True
    margin = 1e-11 * max(1.0, ratio)
    for value in drifts:
        if not math.isfinite(value) or value < margin:
            return True
        if any(abs(value - bound) < margin for bound in (0.00025, 0.001, 0.01)):
            return True
    return False


def _drifts(model, before, after):
    """Use a direct calculation when QR loses precision near a boundary."""
    scale = math.fsum(_norm_sq(o.Y) for o in model.observations)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Input must have positive finite norm")
    try:
        drifts = _qr_drifts(before, after, scale)
        if not _ambiguous(before, after, scale, drifts):
            return drifts
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
        pass
    return _direct_drifts(model, before, after)


def compare(model, before, after, *, use_qr=False):
    """Assign one common permutation and sign for the two cosine matrices."""
    # The QR identity requires complete observations. A direct, masked
    # reduction also matches the original dense and missing-data benchmarks.
    if use_qr and model._complete_single_group:
        drifts = _drifts(model, before, after)
    else:
        drifts = _direct_drifts(model, before, after)
    z, w, a, araw = before
    z2, w2, b, braw = after
    u, ok1 = unit(z[:, a])
    v, ok2 = unit(z2[:, b])
    g, ok3 = unit(w[:, a])
    h, ok4 = unit(w2[:, b])
    A = u.T @ v
    B = g.T @ h
    i, j = linear_sum_assignment(-np.abs(A + B))
    sign = np.where((A + B)[i, j] < 0, -1.0, 1.0)
    scores = sign * A[i, j]
    loads = sign * B[i, j]
    valid = ok1 and ok2 and ok3 and ok4 and bool(araw.any()) and bool(braw.any())
    res = dict(
        K_from=int(a.sum()),
        K_to=int(b.sum()),
        entered=np.flatnonzero(braw & ~araw).tolist(),
        exited=np.flatnonzero(araw & ~braw).tolist(),
        same_keep=bool((a == b).all()),
        same_raw=bool((araw == braw).all()),
        unmatched=abs(int(a.sum() - b.sum())),
        valid=valid,
    )
    for name, p in [("Z", scores), ("W", loads)]:
        res[name + "_min"] = float(p.min()) if valid else None
        res[name + "_median"] = float(np.median(p)) if valid else None
    res.update(full_drift=drifts[0], retained_drift=drifts[1])
    return res
