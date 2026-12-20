"""Public user-facing API."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Optional

from .config import (
    ABLATION_LOCAL_PRECISION,
    CLINGHyperparameters,
    LocalPrecisionHyperparameters,
    ModelOptions,
    ShrinkageHyperparameters,
    TrainingOptions,
    paper_defaults_for_n,
)
from .data import MultiviewDataset
from .inference import run_mfvi as _run_mfvi
from .inference.vi_loop import resolved_options, supports_stability
from .model import CLINGModel, build_model
from .model_ard import CLINGModelARD, build_model_ard
from .model_mgp import CLINGModelMGP, build_model_mgp
from .model_pooling import CLINGModelPooling, build_model_pooling
from .results import FittedModel, TrainingSummary

logger = logging.getLogger(__name__)


def _as_dataset(Y, view_names, center, scale_views, groups, center_groups):
    if isinstance(Y, MultiviewDataset):
        return Y
    return MultiviewDataset.from_arrays(
        Y, view_names=view_names, center=center, scale_views=scale_views,
        groups=groups, center_groups=center_groups,
    )


def build(
    Y,
    K_init: int = 30,
    *,
    variant: str = "cling",
    view_names: Optional[Sequence[str]] = None,
    hp: Optional[CLINGHyperparameters] = None,
    center: bool = True,
    scale_views: bool = False,
    init_mode: str = "pca",
    seed: Optional[int] = None,
    groups: Optional[Sequence] = None,
    center_groups: bool = True,
    ard_factors: Optional[bool] = None,
):
    """Build a fresh CLING model from a list of view arrays.

    See the module docs / :func:`fit` for parameter details. Note that
    :func:`build` does NOT apply the sample-size-adaptive default prior:
    when ``hp`` is ``None`` it uses the library-default shrinkage. The
    N-adaptive operating point (:func:`cling.config.paper_defaults_for_n`)
    is applied by :func:`fit` (and by the benchmark adapter), which have
    the data in hand; call :func:`fit` for the automatic behaviour, or pass
    an explicit ``hp`` here.
    """
    dataset = _as_dataset(Y, view_names, center, scale_views, groups, center_groups)

    options = ModelOptions(
        K_init=K_init,
        init_mode=init_mode,
        center=center,
        seed=seed,
        center_groups=center_groups,
        ard_factors=ard_factors,
    )

    variant = str(variant).strip().lower().replace("-", "_")
    if variant == "cling":
        return build_model(dataset, options, hp=hp)
    if variant == "cling_pooling":
        return build_model_pooling(dataset, options, hp=hp)
    if variant == "cling_mgp":
        return build_model_mgp(dataset, options, hp=hp)
    if variant == "cling_ard":
        return build_model_ard(dataset, options, hp=hp)
    raise ValueError(
        f"variant must be one of 'cling', 'cling_pooling', 'cling_mgp', "
        f"'cling_ard'; got {variant!r}."
    )


def run(
    model,
    options: Optional[TrainingOptions] = None,
    *,
    seed: Optional[int] = None,
    K_init: Optional[int] = None,
    init_mode: Optional[str] = None,
) -> FittedModel:
    """Run mean-field variational inference on ``model`` in place.

    Returns a :class:`FittedModel` exposing factors, loadings, and the
    training trace at the recorded sweeps. ``options`` defaults to :class:`TrainingOptions`
    (the library defaults); :func:`fit` is the entry point that applies the
    sample-size-adaptive operating point.
    """
    opts = resolved_options(model, options if options is not None else TrainingOptions())
    logger.info("CLING training: mode=%s, max_iter=%d", opts.convergence_mode, opts.max_iter)
    summary = _run_mfvi(model, opts)
    training_summary = TrainingSummary(
        n_iterations=int(summary["n_iterations"]),
        final_elbo=float(summary["final_elbo"]),
        converged=bool(summary["converged"]),
        elbo_history=tuple(summary["elbo_history"]),
        K_history=tuple(summary["K_history"]),
        stability=summary.get("stability"),
    )
    inferred_K_init = K_init
    if inferred_K_init is None and training_summary.K_history:
        inferred_K_init = int(training_summary.K_history[0])
    return FittedModel.from_model(
        model,
        training_summary,
        seed=seed,
        K_init=inferred_K_init,
        init_mode=init_mode,
        training_options=opts,
    )


def fit(
    Y,
    K_init: int = 30,
    *,
    variant: str = "cling",
    view_names: Optional[Sequence[str]] = None,
    hp: Optional[CLINGHyperparameters] = None,
    center: bool = True,
    scale_views: bool = False,
    init_mode: str = "pca",
    seed: Optional[int] = None,
    groups: Optional[Sequence] = None,
    center_groups: bool = True,
    ard_factors: Optional[bool] = None,
    max_iter: Optional[int] = None,
    convergence_mode: Optional[str] = None,
    prune_warmup: Optional[int] = None,
    prune_every: int = 1,
    prune_threshold: Optional[float] = None,
    training: Optional[TrainingOptions] = None,
) -> FittedModel:
    """Build and fit CLING, with a reproducible stability check by default.

    Standard centered, unscaled, single-group CLING without score ARD or
    in-fit pruning uses the stability rule. It checks factor retention,
    directions, reconstructions and the ELBO every 250 sweeps. The default
    limit is 48,000 sweeps. The trace records checkpoint sweep numbers in
    fitted.training.history_iterations. All K columns remain available.

    Request convergence_mode="stability" to require this path. For CLING-MGP
    and CLING-ARD the stability rule requires an explicit request. Other
    configurations default to the legacy "slow" rule (4,000 sweeps).
    "slow", "medium" and "fast" sample the ELBO every sweep. An explicit
    training object overrides the individual training keywords.

    Without explicit priors, standard fits use Gamma(3, 2.5) up to 1,000
    samples and Gamma(3, 1) above that count. For reproducibility, supplying
    a legacy training object retains the earlier library prior defaults.
    """
    dataset = _as_dataset(Y, view_names, center, scale_views, groups, center_groups)
    pd = paper_defaults_for_n(dataset.N)
    variant = str(variant).strip().lower().replace("-", "_")
    # Historically, an explicit training object bypassed the adaptive prior.
    # Preserve that behavior when auto falls back to the legacy loop.
    use_defaults = training is None or (
        training.convergence_mode in ("auto", "stability")
        and supports_stability(
            dataset, variant == "cling", ard_factors, training,
            ablation=variant in ("cling_mgp", "cling_ard"),
        )
    )

    auto_ref: str = "first"
    auto_ref_iter: Optional[int] = None
    if hp is None and use_defaults:
        ablation = variant in ("cling_mgp", "cling_ard")
        hp = CLINGHyperparameters(
            shrinkage=ShrinkageHyperparameters(**pd["shrinkage"]),
            precision=ABLATION_LOCAL_PRECISION if ablation else LocalPrecisionHyperparameters(),
        )
        auto_ref = pd["convergence_ref"]
        auto_ref_iter = pd["convergence_ref_iter"]
        if convergence_mode is None:
            convergence_mode = pd["convergence_mode"]
        if prune_warmup is None:
            prune_warmup = pd["prune_warmup"]
        if prune_threshold is None:
            prune_threshold = pd["prune_threshold"]
    # Fall-backs for the non-auto path (explicit hp/training given).
    if convergence_mode is None:
        convergence_mode = "auto"
    if prune_warmup is None:
        prune_warmup = 250

    model = build(
        dataset,
        K_init=K_init,
        variant=variant,
        view_names=view_names,
        hp=hp,
        center=center,
        scale_views=scale_views,
        init_mode=init_mode,
        seed=seed,
        groups=groups,
        center_groups=center_groups,
        ard_factors=ard_factors,
    )
    if training is None:
        training = TrainingOptions(
            max_iter=max_iter,
            convergence_mode=convergence_mode,
            prune_warmup=prune_warmup,
            prune_every=prune_every,
            prune_threshold=prune_threshold,
            convergence_ref=auto_ref,
            convergence_ref_iter=auto_ref_iter,
        )
    return run(
        model,
        options=training,
        seed=seed,
        K_init=K_init,
        init_mode=init_mode,
    )


__all__ = [
    "build",
    "run",
    "fit",
    "CLINGModel",
    "CLINGModelMGP",
    "CLINGModelARD",
    "CLINGModelPooling",
]
