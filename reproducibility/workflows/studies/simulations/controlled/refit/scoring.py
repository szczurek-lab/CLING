"""Post-fit recovery metrics on the exact simulated inputs, outside fitting time."""

import numpy as np

from common.metrics import (
    explained_variance_per_view,
    explained_variance_total,
    factor_recovery_hungarian,
    loading_support_metrics,
)


def score(views, truth, method, Z, W, keep):
    """Score selected columns and record the actual matching denominators.

    The linear benchmark uses centered observations and original-scale fitted
    loadings. MOJITOO and Multigrate project those observations onto every
    returned coordinate without an additional intercept. MOJITOO's signed
    feature associations are separate from that projection.
    """
    key = method.lower()
    names = sorted(views)
    planted, all_z = np.asarray(truth["Z"]), np.asarray(Z, dtype=float)
    mask = np.asarray(keep)
    if (planted.ndim != 2 or all_z.ndim != 2 or all_z.shape[0] != planted.shape[0]
            or mask.shape != (all_z.shape[1],) or mask.dtype.kind != "b"
            or not mask.any() or not np.isfinite(planted).all()
            or not np.isfinite(all_z).all()):
        raise ValueError("Invalid scores or selection. No-embedding attempts must be logged separately.")
    if key in ("mojitoo", "multigrate"):
        if not mask.all() or W is not None:
            raise ValueError(f"{key} requires the entire embedding and no surrogate input loadings")
        if key == "multigrate" and all_z.shape[1] != 30:
            raise ValueError("Expected 30 Multigrate coordinates")
    elif W is None or sorted(W) != names:
        raise ValueError(f"Missing original-scale fitted loadings for {key}")

    z = all_z[:, mask] if not mask.all() else all_z
    x_raw = [np.asarray(views[name], dtype=float) for name in names]
    weights_true = [truth["W_" + name] for name in names]
    support_true = [truth["support_" + name] for name in names]
    for i, x in enumerate(x_raw):
        if (x.ndim != 2 or x.shape[0] != planted.shape[0] or not np.isfinite(x).all()
                or weights_true[i].shape != (x.shape[1], planted.shape[1])
                or support_true[i].shape != weights_true[i].shape):
            raise ValueError(f"Inconsistent input or truth dimensions for {names[i]}")
    centered = [x - x.mean(axis=0, keepdims=True) for x in x_raw]
    if key in ("mojitoo", "multigrate"):
        inverse = np.linalg.pinv(z)
        fitted = [(inverse @ x).T for x in centered]
        associations = [x.T @ z for x in x_raw] if key == "mojitoo" else None
    else:
        fitted = []
        for name, x in zip(names, x_raw):
            wm = np.asarray(W[name], dtype=float)
            if wm.shape != (x.shape[1], all_z.shape[1]) or not np.isfinite(wm).all():
                raise ValueError(f"Invalid loadings for {name}")
            fitted.append(wm[:, mask])
        associations = fitted

    recovery, pairs = factor_recovery_hungarian(planted, z)
    total = explained_variance_total(centered, z, fitted)
    per_view = explained_variance_per_view(centered, z, fitted)
    if not np.isfinite([recovery, total, *per_view]).all():
        raise ArithmeticError("Non-finite recovery or variance explained")
    if key in ("mojitoo", "multigrate") and not -1e-10 <= total <= 1 + 1e-10:
        raise ArithmeticError("Embedding reconstruction variance outside the OLS range")

    support = dict.fromkeys(("precision", "recall", "f1", "jaccard"))
    n_supported = None
    if associations is not None:
        support = loading_support_metrics(
            W_true=weights_true, support_masks_true=support_true, W_est=associations,
            Z_true=planted, Z_est=z, sparsity=float(np.asarray(truth["sparsity"]).item()),
        )
        if not np.isfinite(list(support.values())).all():
            raise ArithmeticError("Non-finite support metric")
        n_supported = sum(int(m[:, i].any()) for i, _ in pairs for m in support_true)
    return {
        "K_true": planted.shape[1], "K_eff": z.shape[1],
        "K_error": z.shape[1] - planted.shape[1],
        "matched_pairs": len(pairs), "supported_factor_views": n_supported,
        "factor_recovery": float(recovery),
        "var_expl_total": float(total), "var_expl_per_view": per_view.tolist(),
        **{"loading_" + k: v for k, v in support.items()},
    }
