"""Presence masks for the signed simulation inputs to Multigrate."""

from typing import Any, Dict, List

import numpy as np


def _make_masked_inference_input(module):
    """Treat only all-zero rows as missing modalities in signed data."""
    import torch                                                    # type: ignore
    from scvi import REGISTRY_KEYS                                   # type: ignore

    def _get_inference_input(self, tensors):
        x = tensors[REGISTRY_KEYS.X_KEY]

        cont_key = REGISTRY_KEYS.CONT_COVS_KEY
        cont_covs = tensors[cont_key] if cont_key in tensors.keys() else None

        cat_key = REGISTRY_KEYS.CAT_COVS_KEY
        cat_covs = tensors[cat_key] if cat_key in tensors.keys() else None

        xs = torch.split(x, self.input_dims, dim=-1)
        masks = torch.stack([(xm != 0).any(dim=1) for xm in xs], dim=1)

        return {"x": x, "cat_covs": cat_covs, "cont_covs": cont_covs, "masks": masks}

    return _get_inference_input


def _mask_fractions(views: List[np.ndarray]) -> Dict[str, Any]:
    """Compare the default row-sum mask with the observed-entry mask."""
    up = np.stack([v.sum(axis=1) > 0 for v in views], axis=1)        # (N, M)
    pt = np.stack([(v != 0).any(axis=1) for v in views], axis=1)     # (N, M)
    return dict(
        upstream_present_per_view=[float(c) for c in up.mean(axis=0)],
        upstream_all_views_present=float((up.all(axis=1)).mean()),
        upstream_no_view_present=float((~up.any(axis=1)).mean()),
        patched_present_per_view=[float(c) for c in pt.mean(axis=0)],
        patched_all_views_present=float((pt.all(axis=1)).mean()),
    )
