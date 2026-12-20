"""Evaluation-only formulas shared by the controlled CLING runs. No fitted model imports."""

import csv
import io
import json
import os
import tempfile

import numpy as np
from studies.gbm.controlled.paths import require as check

CUTS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05)


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    """Atomic and idempotent. Reject changes to an existing completed output."""
    if path.suffix == ".csv":
        check(data and all(set(r) == set(data[0]) for r in data), "CSV schema mismatch")
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        blob = buf.getvalue().encode()
    elif path.suffix == ".json":
        blob = (
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False, default=lambda v: v.item())
            + "\n"
        ).encode()
    else:
        raise ValueError("unsupported file extension")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(blob)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            check(path.read_bytes() == blob, "different prior output at " + path.name)


def keep_indices(strength, cut):
    """No-cut comparator keeps all columns, even constant ones."""
    s = np.asarray(strength, dtype=float)
    check(s.ndim == 1 and s.size and np.isfinite(s).all() and cut in CUTS, "bad threshold request")
    idx = np.arange(len(s)) if cut == 0 else np.flatnonzero(s >= cut)
    return (idx, False) if idx.size else (np.array([np.argmax(s)]), True)


def separate_r2(y, mask, tss, z, w):
    """Verify every single-factor statistic using direct residuals on observed entries."""
    check(
        y.shape == mask.shape == (len(z), len(w)) and w.shape[1] == z.shape[1],
        "inconsistent single-factor dimensions",
    )
    r2 = np.empty(z.shape[1])
    residual = np.empty_like(y)
    complete = mask.all()
    for col in range(z.shape[1]):
        np.multiply(z[:, col, None], w[None, :, col], out=residual)
        np.subtract(y, residual, out=residual)
        if not complete:
            residual *= mask
        r2[col] = 1.0 - float(np.einsum("ij,ij->", residual, residual)) / tss
    return np.clip(r2, 0.0, 1.0)


def eta2(labels, z):
    """Columnwise eta squared and raw (possibly negative) adjusted R2 on observed labels."""
    y = np.asarray(labels)
    x = np.asarray(z, dtype=float)
    check(
        y.ndim == 1 and x.ndim == 2 and len(y) == len(x) and np.isfinite(x).all(),
        "invalid association inputs",
    )
    classes, group = np.unique(y, return_inverse=True)
    n, g = len(y), len(classes)
    check(n > g and g > 1, "insufficient observations for adjusted association")
    avg = x.mean(axis=0)
    total = np.sum((x - avg) ** 2, axis=0)
    between = sum(
        np.count_nonzero(group == i) * (x[group == i].mean(0) - avg) ** 2 for i in range(g)
    )
    valid = (np.ptp(x, axis=0) > 0) & (total > 0)
    raw = np.divide(between, total, out=np.zeros_like(total), where=valid)
    check(np.all(raw >= 0) and np.all(raw <= 1 + 1e-8), "invalid eta squared")
    adj = np.where(valid, 1.0 - (1.0 - raw) * (n - 1) / (n - g), 0.0)
    # Independent least-squares check, including the intercept in the class indicator span.
    if valid.any():
        h = (group[:, None] == np.arange(g)).astype(float)
        # Standardize to avoid loss of precision for very small but nonzero factors.
        norm = (x[:, valid] - avg[valid]) / np.sqrt(total[valid])
        err = norm - h @ np.linalg.lstsq(h, norm, rcond=None)[0]
        check(
            np.max(np.abs(raw[valid] - (1.0 - np.sum(err**2, axis=0)))) < 1e-8,
            "ANOVA disagrees with direct projection",
        )
    return raw, adj, valid
