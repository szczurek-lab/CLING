"""SOFA adapter for the G-CIMP-guided GBM comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base import MethodAdapter, MethodResult
from ..metrics.variance import (
    explained_variance_per_view,
    explained_variance_per_factor_view,
)


def _binarize_guide(series: "pd.Series", positive: str) -> np.ndarray:
    """Map a categorical guide column to {0.0, 1.0}, NaN preserved (masked by SOFA).

    The positive class is matched case-insensitively as a substring (so
    'G-CIMP', 'G_CIMP', 'gcimp' all hit) provided the value is not an explicit
    negative ('non-...'). Missing values stay NaN.
    """
    pos = positive.strip().lower().replace("_", "-")
    out = np.full(len(series), np.nan, dtype=float)
    for i, v in enumerate(series.to_numpy()):
        if pd.isna(v):
            continue
        s = str(v).strip().lower().replace("_", "-")
        if s in ("nan", ""):
            continue
        out[i] = 1.0 if (pos in s and not s.startswith("non")) else 0.0
    return out


def _encode_categorical_guide(series: "pd.Series") -> Tuple[np.ndarray, List[str]]:
    """Map a categorical guide column to float class-codes {0..k-1}, NaN for missing.

    Returns ``(codes, classes)`` where ``classes`` are the sorted string labels
    and ``codes[i]`` is the float index of sample i's class (NaN if missing:
    NaN / '' / 'nan', matching _binarize_guide's masking). Encoding to a *float*
    array here -- rather than handing get_ad a raw object column -- sidesteps the
    str-vs-NaN ordering error LabelEncoder raises on a mixed object column with
    missing values, while still landing as a clean integer-coded multinomial
    guide once get_ad re-encodes it and tags the modality ``llh='multinomial'``.
    The masked (missing) rows are carried out of the guide likelihood via
    obsm['mask'], exactly like the binary guide.
    """
    labels: List[Optional[str]] = []
    for v in series.to_numpy():
        if pd.isna(v):
            labels.append(None)
            continue
        s = str(v).strip()
        labels.append(None if (s == "" or s.lower() == "nan") else s)
    classes = sorted({s for s in labels if s is not None})
    code = {c: float(i) for i, c in enumerate(classes)}
    codes = np.array(
        [code[s] if s is not None else np.nan for s in labels], dtype=float
    )
    return codes, classes


class SofaAdapter(MethodAdapter):
    """Fit SOFA using the observed G-CIMP calls supplied by the GBM workflow."""

    def fit(
        self,
        data: Dict[str, np.ndarray],
        K_max: int,
        hparams: Dict[str, Any],
        seed: int,
        ann: Optional["pd.DataFrame"] = None,
    ) -> MethodResult:
        # Deferred (absolute) imports -> resolve to the installed biosofa stack;
        # only triggered when this adapter actually runs (cling-sofa env).
        import sofa
        import torch
        from muon import MuData
        try:
            from sofa.tl import get_ad, get_loadings
        except ImportError:                       # older/newer package layout
            from sofa.utils.utils import get_ad, get_loadings

        view_names = sorted(data.keys())          # ['expression', 'methylation']
        n = int(next(iter(data.values())).shape[0])
        idx = [f"s{i}" for i in range(n)]         # synthetic obs ids; only ORDER matters

        if ann is None:
            raise RuntimeError("SOFA requires annotations for the guide.")
        ann_cols = list(getattr(ann, "columns", []))
        default_sf = float(hparams.get("scaling_factor", 0.1))
        guides = hparams.get("guides")
        if guides is None:
            guides = [{
                "covariate": str(hparams.get("guide", "gcimp")),
                "encoding": "binary",
                "positive": str(hparams.get("guide_positive", "G-CIMP")),
            }]
        n_guided = int(hparams.get("n_guided", len(guides)))

        # one guide modality per guide, each with its matching biosofa likelihood
        Ymods: Dict[str, Any] = {}
        for spec in guides:
            cov = str(spec["covariate"])
            name = str(spec.get("name", cov))
            enc = str(spec.get("encoding", "binary")).lower()
            sf = float(spec.get("scaling_factor", default_sf))
            if cov not in ann_cols:
                raise RuntimeError(
                    f"SOFA guide covariate {cov!r} not in sample annotations "
                    f"(have: {ann_cols})."
                )
            if enc in ("binary", "bernoulli"):
                pos = str(spec.get("positive", "G-CIMP"))
                y = _binarize_guide(ann[cov], pos)
                n_pos, n_neg = int(np.nansum(y == 1.0)), int(np.nansum(y == 0.0))
                n_mask = int(np.isnan(y).sum())
                print(f"[sofa] guide={name!r} (col={cov!r}) binary positive~{pos!r}: "
                      f"pos={n_pos} neg={n_neg} missing/masked={n_mask}", flush=True)
                if n_pos == 0 or n_neg == 0:
                    raise RuntimeError(
                        f"binary guide {cov!r} collapsed to one class "
                        f"(pos={n_pos}, neg={n_neg}); check 'positive'."
                    )
                Ymods[name] = get_ad(pd.DataFrame({name: y}, index=idx),
                                    llh="bernoulli", scaling_factor=sf)
            elif enc in ("categorical", "multinomial"):
                codes, classes = _encode_categorical_guide(ann[cov])
                n_obs = int(np.isfinite(codes).sum())
                print(f"[sofa] guide={name!r} (col={cov!r}) categorical: {len(classes)} classes "
                      f"{classes} observed={n_obs} "
                      f"missing/masked={codes.shape[0] - n_obs}", flush=True)
                if len(classes) < 2:
                    raise RuntimeError(
                        f"categorical guide {cov!r} has <2 observed classes "
                        f"({classes}); nothing to steer."
                    )
                # get_ad LabelEncodes these float codes -> 0..k-1 and tags the
                # modality llh='multinomial'; SOFA fits a k-way softmax head on
                # the single design-selected factor.
                Ymods[name] = get_ad(pd.DataFrame({name: codes}, index=idx),
                                    llh="multinomial", scaling_factor=sf)
            elif enc in ("continuous", "gaussian", "numeric"):
                yv = pd.to_numeric(ann[cov], errors="coerce").to_numpy(dtype=float)
                n_obs = int(np.isfinite(yv).sum())
                print(f"[sofa] guide={name!r} (col={cov!r}) continuous: observed={n_obs} "
                      f"missing/masked={yv.shape[0] - n_obs}", flush=True)
                if n_obs < 2:
                    raise RuntimeError(
                        f"continuous guide {cov!r} has <2 observed values."
                    )
                Ymods[name] = get_ad(pd.DataFrame({name: yv}, index=idx),
                                    llh="gaussian", scaling_factor=sf, scale=True)
            else:
                raise ValueError(
                    f"unknown guide encoding {enc!r} for covariate {cov!r} "
                    "(use 'binary', 'categorical', or 'continuous')."
                )
        Ymdata = MuData(Ymods)

        # ---- views as Gaussian MuData (data already per-feature z-scored) ----
        Xmods = {}
        for k in view_names:
            arr = np.asarray(data[k], dtype=float)
            df = pd.DataFrame(arr, index=idx,
                              columns=[f"{k}_{j}" for j in range(arr.shape[1])])
            Xmods[k] = get_ad(df, llh="gaussian", scale=False)
        Xmdata = MuData(Xmods)

        # ---- design: steer the i-th guide modality onto the i-th factor ----
        design = np.zeros((len(Ymdata.mod), int(K_max)), dtype=float)
        for i in range(min(n_guided, len(Ymdata.mod), int(K_max))):
            design[i, i] = 1.0
        design = torch.tensor(design)

        # ---- fit: two-stage schedule, seeded (predict only on the final stage) ----
        device = str(hparams.get("device", "cpu"))
        schedule = hparams.get("n_steps", [[6000, 0.01], [3000, 0.005]])
        model = sofa.SOFA(Xmdata=Xmdata, num_factors=int(K_max), Ymdata=Ymdata,
                          design=design, device=device, seed=int(seed), verbose=False)
        last = len(schedule) - 1
        for stage, (n_steps, lr) in enumerate(schedule):
            model.fit(n_steps=int(n_steps), lr=float(lr), predict=(stage == last))

        # ---- factors + loadings (transpose factors x features -> features x factors) ----
        Z = np.asarray(model.Z, dtype=float)                       # (N, K)
        K = int(Z.shape[1]) if Z.size else 0
        W: List[np.ndarray] = []
        for k in view_names:
            try:
                Wk = np.asarray(get_loadings(model, view=k), dtype=float)
            except Exception:
                Wk = np.asarray(model.W[view_names.index(k)], dtype=float)
            if Wk.shape == (K, data[k].shape[1]):                  # (K, D) -> (D, K)
                Wk = Wk.T
            W.append(Wk)

        # ---- variance via SHARED helpers, against the views SOFA modeled ----
        views = [np.asarray(Xmods[k].X, dtype=float) for k in view_names]
        if K > 0:
            var_view = explained_variance_per_view(views, Z, W)
            var_kv = explained_variance_per_factor_view(views, Z, W)
            var_total = float(np.mean(var_view))
        else:
            var_view, var_kv = np.zeros(len(views)), np.empty((0, len(views)))
            var_total = float("nan")

        # ---- VI trace (SOFA is variational; populate what base.py exposes) ----
        hist = np.asarray(getattr(model, "history", []), dtype=float).ravel()
        final_elbo = float(hist[-1]) if hist.size else None
        n_iter = int(sum(int(s[0]) for s in schedule))

        return MethodResult(
            Z=Z, W=W, K_eff=K, K_max=int(K_max),
            var_expl_total=var_total,
            var_expl_per_view=np.asarray(var_view),
            var_expl_per_factor_view=np.asarray(var_kv),
            elbo_history=(hist if hist.size else None),
            K_history=None,                        # SOFA does not drop factors in-fit
            n_iterations=n_iter,
            final_elbo=final_elbo,
            converged=None,                        # no explicit convergence flag exposed
            method=self.name, seed=int(seed), hparams=dict(hparams), success=True,
        )
