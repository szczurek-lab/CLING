"""PCA on concatenated views with loadings split by view."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from sklearn.decomposition import PCA

from .base import MethodAdapter, MethodResult
from ..metrics.variance import (
    explained_variance_per_view,
    explained_variance_per_factor_view,
)


class PcaAdapter(MethodAdapter):
    """Adapter for PCA on concatenated multi-view data."""

    def fit(
        self,
        data: Dict[str, np.ndarray],
        K_max: int,
        hparams: Dict[str, Any],
        seed: int,
    ) -> MethodResult:
        view_names = sorted(data.keys())
        # Per-view centering. Match what CLING / MOFA do.
        views_centered = [
            data[k] - np.nanmean(data[k], axis=0, keepdims=True) for k in view_names
        ]
        if bool(hparams.get("scale_views", False)):
            scaled = []
            for v in views_centered:
                rms = float(np.sqrt(np.nanmean(v ** 2)))
                scaled.append(v / rms if (rms > 0.0 and np.isfinite(rms)) else v)
            views_centered = scaled
        D = [v.shape[1] for v in views_centered]

        stacked = np.concatenate(views_centered, axis=1)

        n_components = min(int(K_max), stacked.shape[0], stacked.shape[1])
        model = PCA(n_components=n_components, random_state=int(seed))
        Z_full = model.fit_transform(stacked)

        # The study workers apply their common retention rule after extraction.
        _pt = hparams.get("prune_threshold", 0.01)
        if _pt is None:
            keep = np.ones(model.explained_variance_ratio_.shape[0], dtype=bool)
        else:
            keep = model.explained_variance_ratio_ > float(_pt)
        K_eff = int(keep.sum())

        if K_eff == 0:
            return MethodResult(
                Z=np.empty((Z_full.shape[0], 0)),
                W=[np.empty((d, 0)) for d in D],
                K_eff=0,
                K_max=int(K_max),
                var_expl_total=float("nan"),
                var_expl_per_view=np.zeros(len(view_names)),
                var_expl_per_factor_view=np.empty((0, len(view_names))),
                method=self.name,
                seed=int(seed),
                hparams=dict(hparams),
                success=True,
            )

        Z = Z_full[:, keep]
        comps = model.components_[keep, :]                    # (K_eff, sum D_m)
        W_blocks = np.split(comps, np.cumsum(D)[:-1], axis=1)  # list of (K_eff, D_m)
        W = [Wm.T for Wm in W_blocks]                          # list of (D_m, K_eff)

        var_view = explained_variance_per_view(views_centered, Z, W)
        var_kv = explained_variance_per_factor_view(views_centered, Z, W)

        return MethodResult(
            Z=Z,
            W=W,
            K_eff=K_eff,
            K_max=int(K_max),
            var_expl_total=float(np.mean(var_view)),
            var_expl_per_view=var_view,
            var_expl_per_factor_view=var_kv,
            method=self.name,
            seed=int(seed),
            hparams=dict(hparams),
            success=True,
        )
