"""MOFA adapter. The controlled benchmarks disable dropping during training."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .base import MethodAdapter, MethodResult
from ..metrics.variance import (
    explained_variance_per_view,
    explained_variance_per_factor_view,
)


class MofaAdapter(MethodAdapter):
    """Adapter for MOFA+ (https://github.com/bioFAM/mofapy2)."""

    def fit(
        self,
        data: Dict[str, np.ndarray],
        K_max: int,
        hparams: Dict[str, Any],
        seed: int,
    ) -> MethodResult:
        from mofapy2.run.entry_point import entry_point

        # Reject the deprecated alias to make stale configs fail loudly.
        if "drop_factor_threshold" in hparams:
            raise ValueError(
                "hparam 'drop_factor_threshold' has been removed; use "
                "mofapy2's native parameter name 'dropR2' in methods.yaml."
            )

        view_names = sorted(data.keys())
        # MOFA centers automatically; we pre-center for symmetry with CLING.
        views = [data[k] - np.nanmean(data[k], axis=0, keepdims=True) for k in view_names]
        # mofapy2 expects shape (M, G=1) with each cell an (N, D_m) array.
        data_grid: List[List[np.ndarray]] = [[v] for v in views]

        ent = entry_point()
        # scale_views read from hparams (was hardcoded False before 2026-06-04).
        # null/omitted -> False (mofapy2 default, per-view variance preserved);
        # true -> mofapy2 scales each view to unit variance, matching
        # cling.build's scale_views and MuVI's normalize=True.
        ent.set_data_options(
            scale_views=bool(hparams.get("scale_views", False))
        )
        ent.set_data_matrix(
            data_grid,
            views_names=view_names,
            samples_names=None,
            features_names=None,
        )
        ent.set_model_options(
            factors=int(K_max),
            spikeslab_weights=bool(hparams.get("spikeslab_weights", True)),
            ard_weights=bool(hparams.get("ard_weights", True)),
            ard_factors=bool(hparams.get("ard_factors", False)),
            spikeslab_factors=bool(hparams.get("spikeslab_factors", False)),
        )

        # mofapy2 native pruning controls. Only set on the train_opts dict
        # if explicitly provided in hparams; otherwise mofapy2's own
        # defaults apply (dropR2=None, startDrop=1, freqDrop=1).
        train_opts: Dict[str, Any] = {
            "quiet": True,
            "seed": int(seed),
        }
        if "dropR2" in hparams and hparams["dropR2"] is not None:
            train_opts["dropR2"] = float(hparams["dropR2"])
        if "startDrop" in hparams:
            train_opts["startDrop"] = int(hparams["startDrop"])
        if "freqDrop" in hparams:
            train_opts["freqDrop"] = int(hparams["freqDrop"])

        # mofapy2 native convergence controls. Like the pruning keys, each
        # is forwarded only when present in hparams, so a YAML that omits
        # them keeps mofapy2's defaults (iter=1000, convergence_mode="fast").
        # methods.yaml sets iter + "slow" so MOFA runs to tight convergence
        # like CLING (convergence_mode="slow", max_iter=3000).
        if "iter" in hparams and hparams["iter"] is not None:
            train_opts["iter"] = int(hparams["iter"])
        if "convergence_mode" in hparams and hparams["convergence_mode"] is not None:
            train_opts["convergence_mode"] = str(hparams["convergence_mode"])
        if "tolerance" in hparams and hparams["tolerance"] is not None:
            train_opts["tolerance"] = float(hparams["tolerance"])
        if "startELBO" in hparams:
            train_opts["startELBO"] = int(hparams["startELBO"])
        if "freqELBO" in hparams:
            train_opts["freqELBO"] = int(hparams["freqELBO"])

        ent.set_train_options(**train_opts)
        ent.build()

        # mofapy2 sometimes raises SystemExit when all factors are pruned;
        # let it propagate to the runner so the failure is recorded.
        ent.run()

        Z = ent.model.getExpectations()["Z"]["E"]
        W_expectations = ent.model.getExpectations()["W"]
        W = [np.asarray(W_expectations[m]["E"]) for m in range(len(view_names))]
        K_eff = int(Z.shape[1])

        # MOFA's internal variance-explained tables differ slightly across
        # versions; compute uniformly from the (centered) views so all
        # adapters agree.
        if K_eff > 0:
            var_view = explained_variance_per_view(views, Z, W)
            var_kv = explained_variance_per_factor_view(views, Z, W)
            var_total = float(np.mean(var_view))
        else:
            var_view = np.zeros(len(views))
            var_kv = np.empty((0, len(views)))
            var_total = float("nan")

        return MethodResult(
            Z=np.asarray(Z),
            W=W,
            K_eff=K_eff,
            K_max=int(K_max),
            var_expl_total=var_total,
            var_expl_per_view=np.asarray(var_view),
            var_expl_per_factor_view=np.asarray(var_kv),
            method=self.name,
            seed=int(seed),
            hparams=dict(hparams),
            success=True,
        )
