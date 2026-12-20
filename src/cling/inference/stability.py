"""Fixed-width CAVI with the controlled convergence rule."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from ..model import CLINGModel
from .accelerated import Fast
from .diagnostics import compare, snapshot
from .gram import GramSweep
from .monitor import Monitor

CHECK_INTERVAL = 250
# Bound the extra storage for the tall-data basis and its Gram matrix.
_MAX_GRAM_BYTES = 1024**3


def _engine(model):
    width = sum(model.D) + model.K
    if (
        type(model) is CLINGModel  # GramSweep uses canonical shrinkage only.
        and model._complete_single_group
        and model.N > width
        and 8 * width * (model.N + width) <= _MAX_GRAM_BYTES
    ):
        return GramSweep(model)
    return Fast(model)


def run_stability(model, cap, verbose=False):
    """Stop only at qualifying block boundaries. Always evaluate the final sweep."""
    n = int(sum(v.obs_count.sum() for v in model.observations))
    if not any(np.any(v.Y) for v in model.observations):
        raise ValueError("Stability checks require nonzero variance in the centered input.")
    policy = Monitor(n)
    for noise in model.tau:
        noise.refresh_residual()
    initial = float(model.compute_elbo())
    if not np.isfinite(initial):
        raise ArithmeticError("Nonfinite initial ELBO")
    start = perf_counter()
    engine = _engine(model)
    projection_s = perf_counter() - start
    gram = isinstance(engine, GramSweep)
    trace, log = [], []
    prev = None
    monitor_s = 0.0
    with tqdm(total=cap, desc="CLING fit", disable=not verbose) as progress:
        for first in range(0, cap, CHECK_INTERVAL):
            t = min(first + CHECK_INTERVAL, cap)
            for _ in range(t - first):
                engine.step()
            start = perf_counter()
            elbo = engine.objective()
            r = engine.r2().max(axis=1)
            if not np.isfinite(r).all():
                raise ArithmeticError("Nonfinite retention statistic")
            raw = r >= 0.01
            keep = raw.copy()
            if not raw.any():
                # Keep the direction diagnostic defined. A fallback is never
                # evidence of stability and cannot remove any fitted column.
                keep[int(np.argsort(-r)[0])] = True
            state = snapshot(model, keep, raw)
            d = None
            if t % CHECK_INTERVAL:
                # A partial final interval cannot qualify for a block decision.
                passed = None
            elif prev is None:
                passed = policy.add(t, elbo, False, False, None, None, None, None)
            else:
                d = compare(model, prev, state, use_qr=gram)
                passed = policy.add(
                    t, elbo, d["valid"], d["same_raw"], d["Z_min"], d["W_min"],
                    d["full_drift"], d["retained_drift"],
                )
            trace.append(dict(t=t, kept=np.flatnonzero(raw).tolist(), r=r.tolist(), d=d))
            prev = state
            log.append((t, elbo, passed))
            monitor_s += perf_counter() - start
            progress.update(t - first)
            if policy.quick is not None:
                break

    engine.finish()
    if policy.quick is None:
        reason = "cap"
    elif policy.quick == cap:
        reason = "qualified_at_cap"
    elif policy.quick == policy.standard:
        reason = "three_blocks"
    else:
        reason = "early_exit"
    diagnostics = dict(
        n_iterations=t, final_elbo=elbo, reason=reason, mode=engine.mode, monitor_s=monitor_s,
        initial=initial, log=log, trace=trace, standard=policy.standard, quick=policy.quick,
    )
    if gram:
        diagnostics.update(projection_s=projection_s, form=engine.form, min_active=engine.min_active)
    return dict(
        n_iterations=t, final_elbo=elbo, converged=policy.quick is not None,
        elbo_history=tuple(x[1] for x in log), K_history=(model.K,) * len(log),
        stability=diagnostics,
    )
