"""Mean-field variational inference loop."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import CONVERGENCE_THRESHOLDS, TrainingOptions
from .pruning import prune_inactive_factors

logger = logging.getLogger(__name__)

_CONVERGENCE_PATIENCE = 2


def supports_stability(dataset, canonical, score_ard, options, *, ablation=False):
    """Use the same eligibility test before prior selection and before inference."""
    # Opt in explicitly for the two fixed-width ablations. Never switch
    # an archived 'auto' ablation silently to a different training procedure.
    eligible = canonical or (ablation and options.convergence_mode == "stability")
    return (
        eligible and dataset.G == 1 and not score_ard
        and dataset.center and not dataset.scale_views
        and options.prune_threshold is None
    )


def resolved_options(model, options: TrainingOptions) -> TrainingOptions:
    """Resolve the actual rule and ceiling before fitting and saving metadata."""
    from ..model import CLINGModel
    from ..model_ard import CLINGModelARD
    from ..model_mgp import CLINGModelMGP

    mode = options.convergence_mode
    if mode in ("auto", "stability"):
        supported = supports_stability(
            model.dataset, type(model) is CLINGModel, model.eta is not None, options,
            ablation=type(model) in (CLINGModelARD, CLINGModelMGP),
        )
        if mode == "stability" and not supported:
            raise ValueError(
                "Stability mode requires centered, unscaled, single-group CLING, MGP or ARD "
                "without score ARD or in-fit pruning."
            )
        mode = "stability" if supported else "slow"
    limit = options.max_iter if options.max_iter is not None else (48000 if mode == "stability" else 4000)
    if mode == options.convergence_mode and type(options.max_iter) is int:
        return options
    return replace(options, max_iter=int(limit), convergence_mode=mode)


def run_mfvi(model, options: TrainingOptions) -> Dict[str, Any]:
    """Run the resolved inference rule, returning true sweep counts and ELBO samples."""
    options = resolved_options(model, options)
    if options.convergence_mode == "stability":
        from .stability import run_stability

        return run_stability(model, options.max_iter, options.verbose)
    return _run_elbo(model, options)


def _run_elbo(model, options: TrainingOptions) -> Dict[str, Any]:
    """Run mean-field variational inference on a CLING model in place.

    Returns a summary dict with ``elbo_history``, ``K_history``,
    ``n_iterations``, ``final_elbo``, and ``converged``.

    Convergence is declared only when the ELBO-stability, no-prunable-
    factor, and post-prune cool-down conditions hold together, and only
    after the ``prune_warmup`` warm-up. The ELBO-stability test compares
    the change vs the previous iteration to a preset threshold for two
    consecutive iterations; its exact form depends on
    ``options.convergence_ref``:

    * ``"first"`` (default, mofapy2 parity): ``100 * |delta| / |first_elbo|``,
      a percentage of the FIXED pre-training ELBO. Because CLING's vague
      ``Gamma(1e-3, 1e-3)`` tau prior inflates ``|first_elbo|``, this mode
      relies on the ``prune_warmup`` floor to avoid spurious early stops.
    * ``"last"``: the raw fraction ``|delta| / |last_elbo|`` (no x100), the
      pre-rewrite CLING convention; a running reference.
    * ``"warmup"``: ``100 * |delta| / |elbo_ref|`` (percentage) where
      ``elbo_ref`` is the ELBO captured once at ``it == R`` and held FIXED.
      ``R`` is ``convergence_ref_iter`` if set, else ``max(1, prune_warmup)``.
    * ``"warmup_frac"``: identical reference to ``"warmup"`` but the RAW
      fraction ``|delta| / |elbo_ref|`` (no x100). This is the sample-size-
      adaptive default for large N (see ``paper_defaults_for_n``): a fixed,
      non-inflated reference captured just after the vague-tau transient,
      used in earlier large-sample fits. ``delta`` is always the change vs the previous iteration.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None

    threshold = CONVERGENCE_THRESHOLDS[options.convergence_mode]
    _use_last_ref: bool = (options.convergence_ref == "last")
    # "warmup" (x100 percentage) and "warmup_frac" (raw fraction) share the
    # same fixed post-transient reference; they differ only in the x100.
    _use_warmup_ref: bool = (options.convergence_ref == "warmup")
    _use_warmup_frac: bool = (options.convergence_ref == "warmup_frac")
    _capture_warmup: bool = _use_warmup_ref or _use_warmup_frac

    elbo_history: List[float] = []
    K_history: List[int] = []

    # Pre-training ELBO baseline (matches mofapy2's `elbo.iloc[0]`).
    first_elbo: float = float(model.compute_elbo())
    _first_elbo_is_valid: bool = bool(np.isfinite(first_elbo)) and abs(first_elbo) > 0.0

    # Convergence cannot fire before pruning has had a chance to start.
    min_iter_for_convergence: int = max(1, options.prune_warmup)

    # For "warmup"/"warmup_frac": iteration at which the fixed reference |ELBO|
    # is captured. Decoupled from prune_warmup via convergence_ref_iter; falls
    # back to the warm-up iteration if unset.
    _ref_capture_iter: int = (
        int(options.convergence_ref_iter)
        if options.convergence_ref_iter is not None
        else min_iter_for_convergence
    )
    _warmup_ref: Optional[float] = None

    last_successful_prune: int = -1
    convergence_token = 0
    converged = False

    pbar = (
        tqdm(total=options.max_iter, desc="CLING fit", disable=not options.verbose)
        if tqdm is not None
        else None
    )

    for it in range(options.max_iter):
        model.update_step()
        elbo = model.compute_elbo()
        elbo_history.append(elbo)
        K_history.append(model.K)

        # Fall-back baseline for "first": if the pre-training ELBO was
        # non-finite, use the first post-update ELBO instead.
        if not _first_elbo_is_valid and np.isfinite(elbo) and abs(elbo) > 0.0:
            first_elbo = float(elbo)
            _first_elbo_is_valid = True

        # Capture the fixed reference ELBO once, at it == _ref_capture_iter,
        # for the "warmup"/"warmup_frac" references.
        if (
            _capture_warmup
            and _warmup_ref is None
            and it >= _ref_capture_iter
            and np.isfinite(elbo)
            and abs(elbo) > 0.0
        ):
            _warmup_ref = abs(float(elbo))

        if pbar is not None:
            try:
                pbar.set_postfix({"ELBO": f"{elbo:.1f}", "K": model.K})
            except Exception:
                pass
            pbar.update(1)

        # Pruning step (scheduled): at most one factor per call.
        if (
            it > 0
            and it >= options.prune_warmup
            and it % options.prune_every == 0
        ):
            dropped = prune_inactive_factors(
                model,
                threshold=options.prune_threshold,
                min_factors=options.prune_min_factors,
            )
            if dropped >= 0:
                logger.info(
                    "iter %d: pruned factor %d; K -> %d", it, dropped, model.K
                )
                convergence_token = 0
                last_successful_prune = it

        # ELBO-based convergence (two consecutive sub-threshold deltas),
        # gated behind the warm-up and the post-prune cool-down.
        in_cooldown = (
            last_successful_prune >= 0
            and it - last_successful_prune < options.prune_every
        )
        if _use_last_ref:
            _ref = abs(elbo_history[-2]) if len(elbo_history) >= 2 else 0.0
            _ref_valid = bool(np.isfinite(_ref)) and _ref > 0.0
        elif _capture_warmup:
            _ref = _warmup_ref if _warmup_ref is not None else 0.0
            _ref_valid = (_warmup_ref is not None) and _warmup_ref > 0.0
        else:
            _ref = abs(first_elbo)
            _ref_valid = _first_elbo_is_valid
        if (
            it >= min_iter_for_convergence
            and not in_cooldown
            and len(elbo_history) >= 2
            and _ref_valid
        ):
            delta = elbo - elbo_history[-2]
            if _use_last_ref or _use_warmup_frac:
                # Raw fractional change (no x100): "last" or "warmup_frac".
                rel = abs(delta) / (_ref + 1e-12)
            else:
                # Percentage of the fixed reference: "first" or "warmup".
                rel = 100.0 * abs(delta) / _ref
            if rel < threshold:
                convergence_token += 1
                if convergence_token >= _CONVERGENCE_PATIENCE:
                    final_dropped = prune_inactive_factors(
                        model,
                        threshold=options.prune_threshold,
                        min_factors=options.prune_min_factors,
                    )
                    if final_dropped >= 0:
                        logger.info(
                            "iter %d: ELBO stable but factor %d still "
                            "below threshold; pruned and continuing "
                            "(K -> %d)",
                            it, final_dropped, model.K,
                        )
                        convergence_token = 0
                        last_successful_prune = it
                    else:
                        logger.info(
                            "converged at iteration %d (ELBO=%.4f, K=%d)",
                            it + 1, elbo, model.K,
                        )
                        converged = True
                        break
            else:
                convergence_token = 0

    if pbar is not None:
        pbar.close()

    return {
        "elbo_history": tuple(elbo_history),
        "K_history": tuple(K_history),
        "n_iterations": len(elbo_history),
        "final_elbo": elbo_history[-1] if elbo_history else float("nan"),
        "converged": converged,
    }


__all__ = ["run_mfvi"]
