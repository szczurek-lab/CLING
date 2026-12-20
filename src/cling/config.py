"""Hyperparameters and training options."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Optional

# Preset ELBO-convergence thresholds, taken verbatim from mofapy2's
# ``BayesNet.assess_convergence`` (mofapy2.core.BayesNet). Each value is
# the percentage of ``|first_elbo|`` below which the relative ELBO change
# must stay for two consecutive iterations before convergence is declared.
CONVERGENCE_THRESHOLDS = {
    "fast": 5e-4,
    "medium": 5e-5,
    "slow": 5e-6,
}


@dataclass(frozen=True)
class ShrinkageHyperparameters:
    """Hyperparameters for the multiplicative Gamma process prior on delta.

    The first column uses ``(a1, b1)``; subsequent columns use ``(a2, b2)``.
    The default ``Gamma(3, 2.5)`` is the mild shrinkage used for up to 1,000
    samples (see :func:`paper_defaults_for_n`). Pass ``b1 = b2 = 1.0`` for the
    stronger ``Gamma(3, 1)`` used above 1,000 samples.
    """

    a1: float = 3.0
    b1: float = 2.5
    a2: float = 3.0
    b2: float = 2.5


@dataclass(frozen=True)
class LocalPrecisionHyperparameters:
    """Shape and rate parameters for the local precision hierarchy.

    For each loading, CLING uses ``phi ~ Gamma(a_phi, b_phi)`` and
    ``alpha | phi ~ Gamma(a_alpha, b_alpha * phi)``.
    """

    a_alpha: float = 0.1
    b_alpha: float = 0.1
    a_phi: float = 0.5
    b_phi: float = 1.0


@dataclass(frozen=True)
class NoiseHyperparameters:
    """Gamma prior on the per-feature noise precision ``tau``."""

    a_tau: float = 1e-3
    b_tau: float = 1e-3


@dataclass(frozen=True)
class LatentARDHyperparameters:
    """Gamma prior on the group-factor ARD precision ``eta_{g, k}`` on Z.

    Default values match MOFA+'s ``AlphaZ`` node: an essentially improper
    prior (``a = b = 1e-14``) that lets the data fully determine the
    per-group, per-factor activity. With these values, the posterior
    mean reduces to the within-group empirical precision of the
    corresponding Z column.

    Alternatives if ``1e-14`` proves numerically unstable on a given
    dataset:

    - ``a_eta = b_eta = 1e-3`` - almost flat but avoids extreme tails;
      ``E[eta] = 1`` at the prior with ``Var = 10^3``.
    - ``a_eta = b_eta = 5`` (or 10) - strongly informative, pins
      ``eta ~ 1`` so the ARD only departs from N(0, 1) on Z when the
      data strongly disagrees. Useful with very small per-group sample
      counts; conversely damps the eta-as-diagnostic value when groups
      do differ.
    """

    a_eta: float = 1e-14
    b_eta: float = 1e-14


@dataclass(frozen=True)
class CLINGHyperparameters:
    """Bundle of all hyperparameters for the CLING model family."""

    shrinkage: ShrinkageHyperparameters = ShrinkageHyperparameters()
    precision: LocalPrecisionHyperparameters = LocalPrecisionHyperparameters()
    noise: NoiseHyperparameters = NoiseHyperparameters()
    latent_ard: LatentARDHyperparameters = LatentARDHyperparameters()


#: Default for ablation builders and fits. The study sets both priors explicitly.
ABLATION_LOCAL_PRECISION = LocalPrecisionHyperparameters(a_alpha=1.5, b_alpha=1.5)


@dataclass(frozen=True)
class ModelOptions:
    """Model-construction options.

    The trailing ``center_groups`` and ``ard_factors`` fields are placed
    last to keep the positional signature backward-compatible.

    ``K_init``
        Initial (overcomplete) number of latent factors. The default is the
        paper's truncation level of 30; it bounds but does not preselect the
        number of active factors.

    ``ard_factors``
        Controls whether the group-factor ARD precision ``eta_{g, k}``
        is wired into Z's prior. ``None`` means "auto": resolved to
        ``True`` iff the dataset has ``G > 1``, otherwise ``False``.

    ``center_groups``
        Controls per-group feature centering on the dataset side. At
        ``G = 1`` the behaviour matches today's global centering
        exactly.
    """

    K_init: int = 30
    init_mode: str = "pca"          # "pca" or "random"
    center: bool = True
    seed: int | None = None
    center_groups: bool = True
    ard_factors: Optional[bool] = None


@dataclass(frozen=True)
class TrainingOptions:
    """Mean-field VI training options.

    "auto" selects the stability rule for standard single-group CLING
    with centered, unscaled views, fixed width and no score ARD. It selects
    the earlier "slow" ELBO rule for other configurations. Select
    "stability" explicitly to require the controlled path, including
    for the fixed-width CLING-MGP and CLING-ARD ablations. This mode
    checks ELBO, retention, directions and reconstruction every 250 sweeps.
    The 1% mask is diagnostic during training. All columns remain in the model.

    max_iter=None resolves to a safety limit of 48,000 sweeps in
    stability mode or 4,000 with a legacy ELBO mode. An explicit positive
    limit is always respected. Reaching the limit alone does not establish
    convergence.

    The legacy modes "fast", "medium" and "slow" test relative ELBO
    change on two consecutive sweeps. The reference can be the first or
    last value, a fixed warm-up value ("warmup"), or a fixed warm-up
    value with fractional rather than percentage units ("warmup_frac").
    The reference and warm-up fields apply only to these legacy modes.
    Setting prune_threshold enables in-fit pruning in the legacy loop.
    """

    max_iter: Optional[int] = None
    convergence_mode: str = "auto"
    prune_warmup: int = 250
    prune_every: int = 1
    prune_threshold: Optional[float] = None
    prune_min_factors: int = 1
    verbose: bool = True
    # Reference magnitude for the relative-ELBO convergence test:
    # "first" (legacy default),
    # "last" (running previous-iter reference), "warmup" (fixed |ELBO| at the
    # reference iteration, x100), "warmup_frac" (same fixed |ELBO|, raw
    # fraction), or "auto" (resolve by N in fit/adapter). Appended last to
    # keep the positional field order backward-compatible.
    convergence_ref: str = "first"
    # For convergence_ref="warmup"/"warmup_frac": iteration at which the fixed
    # reference |ELBO| is captured, DECOUPLED from prune_warmup. None ->
    # capture at the warm-up iteration (max(1, prune_warmup)). Ignored for the
    # other references. Appended last for positional backward-compatibility.
    convergence_ref_iter: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_iter is not None and (
            isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral) or self.max_iter < 1
        ):
            raise ValueError(f"max_iter must be >= 1; got {self.max_iter}.")
        modes = set(CONVERGENCE_THRESHOLDS) | {"auto", "stability"}
        if self.convergence_mode not in modes:
            raise ValueError(
                f"convergence_mode must be one of "
                f"{sorted(modes)}; got {self.convergence_mode!r}."
            )
        if self.convergence_mode == "stability" and self.prune_threshold is not None:
            raise ValueError("Stability checks require fixed width. Use post-fit factor selection.")
        if self.convergence_ref not in ("first", "last", "warmup", "warmup_frac", "auto"):
            raise ValueError(
                f"convergence_ref must be 'first', 'last', 'warmup', "
                f"'warmup_frac', or 'auto'; got {self.convergence_ref!r}."
            )
        if self.convergence_ref_iter is not None and self.convergence_ref_iter < 1:
            raise ValueError(
                f"convergence_ref_iter must be None or >= 1; "
                f"got {self.convergence_ref_iter}."
            )
        if self.prune_warmup < 0:
            raise ValueError(f"prune_warmup must be >= 0; got {self.prune_warmup}.")
        if self.prune_every < 1:
            raise ValueError(f"prune_every must be >= 1; got {self.prune_every}.")
        # ``prune_threshold=None`` disables R2-based pruning (mofapy2
        # ``dropR2=None`` parity); only range-check an actual threshold.
        if self.prune_threshold is not None and not 0.0 <= self.prune_threshold < 1.0:
            raise ValueError(
                f"prune_threshold must be None or lie in [0, 1); "
                f"got {self.prune_threshold}."
            )
        if self.prune_min_factors < 1:
            raise ValueError(
                f"prune_min_factors must be >= 1; got {self.prune_min_factors}."
            )


__all__ = [
    "CONVERGENCE_THRESHOLDS",
    "ShrinkageHyperparameters",
    "LocalPrecisionHyperparameters",
    "ABLATION_LOCAL_PRECISION",
    "NoiseHyperparameters",
    "LatentARDHyperparameters",
    "CLINGHyperparameters",
    "ModelOptions",
    "TrainingOptions",
    "SAMPLE_SIZE_SWITCH",
    "paper_defaults_for_n",
]


# =============================================================================
# Sample-size-adaptive DEFAULTS (paper operating point)
# =============================================================================
SAMPLE_SIZE_SWITCH: int = 1000


def paper_defaults_for_n(n_samples: int) -> dict:
    """Return the sample-size-adaptive default settings for ``n_samples``.

    The returned dict has keys ``shrinkage`` (a dict of ShrinkageHyperparameters
    fields), ``convergence_ref``, ``convergence_ref_iter``, ``prune_warmup``,
    ``convergence_mode``, and ``prune_threshold``. The global shrinkage prior is
    Gamma(3, 2.5) up to and including 1,000 samples and Gamma(3, 1) above 1,000.
    Model eligibility determines whether automatic mode uses the
    stability rule. Reference and warm-up values specify the fallback
    ELBO rule. No factors are removed during training by default.
    """
    n_samples = int(n_samples)
    shrinkage_rate = 1.0 if n_samples > SAMPLE_SIZE_SWITCH else 2.5
    use_warmup_ref = n_samples >= SAMPLE_SIZE_SWITCH
    return {
        "shrinkage": {"a1": 3.0, "b1": shrinkage_rate, "a2": 3.0, "b2": shrinkage_rate},
        "convergence_ref": "warmup_frac" if use_warmup_ref else "first",
        "convergence_ref_iter": 3 if use_warmup_ref else None,
        "prune_warmup": 150 if use_warmup_ref else 250,
        "convergence_mode": "auto",
        "prune_threshold": None,
    }
