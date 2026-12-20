"""MuVI adapter with loadings returned in the input feature units."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .base import MethodAdapter, MethodResult
from ..metrics.variance import (
    explained_variance_per_view,
    explained_variance_per_factor_view,
)


class MuviAdapter(MethodAdapter):
    """Run MuVI with the view order fixed by the input names."""

    def fit(
        self,
        data: Dict[str, np.ndarray],
        K_max: int,
        hparams: Dict[str, Any],
        seed: int,
    ) -> MethodResult:
        import muvi  # deferred import; only imported when this adapter actually runs

        view_names = sorted(data.keys())
        # MuVI expects a dict view_name -> (N, D_m) array. We preserve the
        # caller-provided keys; ordering is locked by `view_names` so the
        # output W list aligns with `view_names`.
        observations = {k: np.asarray(data[k]) for k in view_names}

        normalize = bool(hparams.get("normalize", True))
        prior_masks = hparams.get("prior_masks", None)
        likelihoods = hparams.get("likelihoods", None)  # default: "normal" everywhere
        device = str(hparams.get("device", "cpu"))
        prune_threshold: Optional[float] = hparams.get("prune_threshold", 0.01)
        if prune_threshold is not None:
            prune_threshold = float(prune_threshold)

        # Per-view standard deviations of the centered original data, used
        # at the end to un-rescale W back to the original-data scale. We
        # compute these now before MuVI sees the data so the values reflect
        # the input data and aren't affected by any internal MuVI mutation.
        view_stds: Dict[str, float] = {}
        for k in view_names:
            orig = np.asarray(data[k], dtype=float)
            centered_orig = orig - np.nanmean(orig, axis=0, keepdims=True)
            sd = float(np.nanstd(centered_orig))
            view_stds[k] = sd if (sd > 0 and np.isfinite(sd)) else 1.0

        model = muvi.MuVI(
            observations=observations,
            n_factors=int(K_max),
            view_names=view_names,
            prior_masks=prior_masks,
            likelihoods=likelihoods,
            normalize=normalize,
            device=device,
        )
        model.fit(seed=int(seed))

        # MuVI returns (N, K) scores and per-view (K, D_m) loadings.
        Z = np.asarray(model.get_factor_scores())
        loadings_raw = model.get_factor_loadings()
        W: List[np.ndarray] = [np.asarray(loadings_raw[k]).T for k in view_names]

        # Match the units of the fitted loadings when computing variance.
        obs_post = model.get_observations()
        if normalize:
            views = []
            for k in view_names:
                arr = np.asarray(obs_post[k])
                mu = np.nanmean(arr, axis=0, keepdims=True)
                sd = np.nanstd(arr)  # global, matches MuVI's own scaling
                if sd == 0 or not np.isfinite(sd):
                    sd = 1.0
                views.append((arr - mu) / sd)
        else:
            views = [np.asarray(obs_post[k]) for k in view_names]

        K_eff = int(Z.shape[1]) if Z.size else 0

        if K_eff > 0 and prune_threshold is not None:
            var_kv_full = explained_variance_per_factor_view(views, Z, W)
            # per-factor explained variance averaged across views
            per_factor_var = np.asarray(var_kv_full).mean(axis=1)
            keep = per_factor_var > prune_threshold
            if not np.all(keep):
                Z = Z[:, keep]
                W = [Wm[:, keep] for Wm in W]
                K_eff = int(Z.shape[1])

        if K_eff > 0:
            var_view = explained_variance_per_view(views, Z, W)
            var_kv = explained_variance_per_factor_view(views, Z, W)
            var_total = float(np.mean(var_view))
        else:
            Z = np.empty((Z.shape[0] if Z.size else 0, 0))
            W = [np.empty((Wm.shape[0] if Wm.size else 0, 0)) for Wm in W]
            var_view = np.zeros(len(views))
            var_kv = np.empty((0, len(views)))
            var_total = float("nan")

        # Final step: un-rescale W back to the original data scale.
        # MuVI fits X_normalized = (X - mu) / sigma ~= Z @ W_normalized.T,
        # so X - mu ~= Z @ (sigma * W_normalized).T = Z @ W_original.T,
        # giving W_original = sigma * W_normalized. Without this step,
        # downstream metric computation in the runners compares MuVI's W
        # (normalized space) against CLING/MOFA's W (original space),
        # giving artificially low loading_f1 / jaccard and inflated MSE.
        #
        # Run AFTER pruning + variance computation so var_* quantities
        # (computed against normalized views) remain valid; they are
        # scale-invariant ratios so the post-scaling absolute magnitudes
        # of W do not affect them.
        if normalize and K_eff > 0:
            for i, k in enumerate(view_names):
                W[i] = W[i] * view_stds[k]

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
