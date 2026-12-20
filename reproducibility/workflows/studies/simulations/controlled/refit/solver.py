"""Simulation-only driver. Keep the 30 fitted columns and all checkpoint results."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

_SRC = Path(__file__).resolve().parents[6] / "src"
sys.path.insert(0, str(_SRC))
import cling  # noqa: E402
if Path(cling.__file__).resolve() != _SRC / "cling" / "__init__.py":
    raise ImportError("A different CLING package was loaded before the simulation solver")
from cling.inference.stability import CHECK_INTERVAL  # noqa: E402

WIDTH = 30
CAP = 48000
METHODS = {"cling": cling.CLINGModel, "cling_ard": cling.CLINGModelARD,
           "cling_mgp": cling.CLINGModelMGP}


def _build(views, seed, method, hparams):
    """Match the original adapter's sorted views, PCA, centering and explicit priors."""
    if method not in METHODS or hparams["variant"] != method:
        raise ValueError("Method and archived CLING variant must match")
    if (hparams.get("init_mode", "pca") != "pca" or not hparams.get("center", True)
            or hparams.get("scale_views", False) or hparams.get("ard_factors", False)):
        raise ValueError("The benchmark requires centered, unscaled PCA and no score ARD")
    prior = hparams["priors"]
    hp = cling.CLINGHyperparameters(
        shrinkage=cling.ShrinkageHyperparameters(**prior["shrinkage"]),
        precision=cling.LocalPrecisionHyperparameters(**prior["precision"]),
    )
    # Explicit ARD settings matter: cling.fit's convenience prior differs.
    local = 1.5 if method == "cling_mgp" else 0.1
    rate = hp.shrinkage.b1
    rates = {"cling": (1.0, 2.5), "cling_mgp": (1.0,), "cling_ard": (2.5,)}
    if (set(prior) != {"shrinkage", "precision"} or rate not in rates[method]
            or prior["shrinkage"] != dict(a1=3., a2=3., b1=rate, b2=rate)
            or prior["precision"] != dict(a_alpha=local, b_alpha=local)):
        raise ValueError(f"Unexpected archived priors for {method}: {prior}")
    names = sorted(views)
    model = cling.build([views[v] for v in names], K_init=WIDTH, variant=method,
                        init_mode="pca", center=True, scale_views=False, seed=int(seed), hp=hp)
    if (type(model) is not METHODS[method] or model.hp != hp or model.eta is not None
            or not model._complete_single_group or model.N > sum(model.D) + WIDTH):
        raise ValueError("Unexpected model or simulation dimensions for complete Fast sweeps")
    return model, names


def run(views, seed, method, hparams):
    """Fit one archived configuration with explicitly requested corrected stopping.

    r2 columns correspond to info['view_names']. K_raw and K_reported are diagnostics
    only. Z and W retain every column in the original order, including inactive ones.
    The encompassing benchmark worker measures wall time independently.
    """
    t0 = perf_counter()
    model, names = _build(views, seed, method, hparams)
    options = cling.TrainingOptions(convergence_mode="stability", max_iter=CAP,
                                    prune_threshold=None, verbose=False)
    t1 = perf_counter()
    fitted = cling.run(model, options=options, seed=int(seed), K_init=WIDTH, init_mode="pca")
    t2 = perf_counter()
    stats = fitted.training
    log = stats.stability
    if (CHECK_INTERVAL != 250 or fitted.training_options != options or not log
            or log["mode"] != "complete" or fitted.K != WIDTH
            or stats.converged != (log["quick"] is not None)
            or stats.n_iterations != (log["quick"] or CAP)
            or (stats.converged and stats.n_iterations % 2000)):
        raise RuntimeError("Unexpected CLING engine, width or stopping decision")
    z = np.asarray(fitted.get_factors())
    w = dict(zip(names, fitted.get_weights()))
    r2 = np.asarray(fitted.variance_explained_per_factor_view())
    if (z.shape != (model.N, WIDTH) or r2.shape != (WIDTH, len(names))
            or any(w[v].shape != (views[v].shape[1], WIDTH) for v in names)
            or not all(np.isfinite(a).all() for a in (z, *w.values(), r2))):
        raise ArithmeticError("Invalid simulation factors, loadings or variance explained")
    best = r2.max(axis=1)
    raw = np.flatnonzero(best >= 0.01).tolist()
    last = log["trace"][-1]
    if (last["kept"] != raw or last["t"] != stats.n_iterations
            or not np.allclose(best, last["r"], atol=1e-10, rtol=1e-10)
            or (stats.converged and not raw)):
        raise ArithmeticError("Post-fit and monitored selection disagree")
    info = dict(variant=method, seed=int(seed), view_names=names, K_init=WIDTH,
                init_mode="pca", center=True, scale_views=False, ard_factors=False,
                resolved_priors=asdict(model.hp), convergence_mode="stability",
                max_iter=CAP, prune_threshold=None, check_interval=CHECK_INTERVAL,
                n_iterations=stats.n_iterations, converged=stats.converged,
                final_elbo=stats.final_elbo, engine=log["mode"], stop_reason=log["reason"],
                stability=log, monitor_s=log["monitor_s"], K_raw=len(raw),
                K_reported=max(1, len(raw)), fallback=not raw, raw_indices=raw,
                build_s=t1-t0, inference_s=t2-t1, extract_s=perf_counter()-t2)
    return dict(Z=z, W=w, r2=r2, info=info)
