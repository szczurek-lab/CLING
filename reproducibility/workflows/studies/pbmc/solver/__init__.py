"""PBMC-specific CAVI using the complete-data score representation."""

import numpy as np
import cling


def fit_pbmc(data, seed, *, cap=48000, k=30):
    """Fit the strong-prior CLING model on two aligned, standardized views.

    Return the full model and a dictionary of checkpoint diagnostics. Keep
    all factors until post-fit selection. A reason of 'cap' means the
    stability criterion was still unsatisfied when the budget expired.
    """
    if set(data) != {"atac", "rna"}:
        raise ValueError("PBMC requires the 'atac' and 'rna' views")
    views = [np.asarray(data[key], dtype=np.float64) for key in ("atac", "rna")]
    if any(v.ndim != 2 or not v.shape[1] for v in views) or len(views[0]) != len(views[1]):
        raise ValueError("Expected aligned, two-dimensional views")
    if k <= 0 or len(views[0]) <= k + sum(v.shape[1] for v in views):
        raise ValueError("PBMC requires positive K and N larger than total features plus K")
    if cap < 250 or cap % 250:
        raise ValueError("cap must be a positive multiple of 250")
    hp = cling.CLINGHyperparameters(
        shrinkage=cling.ShrinkageHyperparameters(a1=3.0, b1=1.0, a2=3.0, b2=1.0),
        precision=cling.LocalPrecisionHyperparameters(
            a_alpha=0.1, b_alpha=0.1, a_phi=0.5, b_phi=1.0
        ),
        noise=cling.NoiseHyperparameters(a_tau=1e-3, b_tau=1e-3),
    )
    if not all(np.isfinite(v).all() for v in views):
        raise ValueError("PBMC requires fully observed inputs")
    fitted = cling.fit(
        views, K_init=k, variant="cling", seed=seed, hp=hp,
        training=cling.TrainingOptions(convergence_mode="stability", max_iter=cap, verbose=False),
    )
    stats = fitted.training.stability
    if stats.get("form") != "gram":
        raise RuntimeError("The controlled PBMC workflow requires the compact Gram solver")
    return fitted.model, stats
