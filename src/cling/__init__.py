"""cling: cross-view latent integration via nonparametric Gamma shrinkage."""

from __future__ import annotations

__version__ = "1.1.0"

from .api import build, fit, run
from .config import (
    ABLATION_LOCAL_PRECISION,
    SAMPLE_SIZE_SWITCH,
    CLINGHyperparameters,
    LatentARDHyperparameters,
    LocalPrecisionHyperparameters,
    ModelOptions,
    NoiseHyperparameters,
    ShrinkageHyperparameters,
    TrainingOptions,
    paper_defaults_for_n,
)
from .data import MultiviewDataset
from .inference import (
    find_inactive_factors,
    prune_inactive_factors,
    run_mfvi,
)
from .model import CLINGModel, build_model
from .model_ard import CLINGModelARD, build_model_ard
from .model_mgp import CLINGModelMGP, build_model_mgp
from .model_pooling import CLINGModelPooling, build_model_pooling
from .results import FittedModel, FittedSnapshot, TrainingSummary

__all__ = [
    "__version__",
    # public API
    "build",
    "run",
    "fit",
    # models
    "CLINGModel",
    "CLINGModelMGP",
    "CLINGModelARD",
    "CLINGModelPooling",
    "build_model",
    "build_model_mgp",
    "build_model_ard",
    "build_model_pooling",
    # data
    "MultiviewDataset",
    # config
    "CLINGHyperparameters",
    "ShrinkageHyperparameters",
    "LocalPrecisionHyperparameters",
    "NoiseHyperparameters",
    "LatentARDHyperparameters",
    "ModelOptions",
    "TrainingOptions",
    "SAMPLE_SIZE_SWITCH",
    "ABLATION_LOCAL_PRECISION",
    "paper_defaults_for_n",
    # results
    "FittedModel",
    "FittedSnapshot",
    "TrainingSummary",
    # inference helpers
    "run_mfvi",
    "find_inactive_factors",
    "prune_inactive_factors",
]
