"""CLING adapter and prior overrides used by the biological benchmarks."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

import numpy as np

from .base import MethodAdapter, MethodResult


_PRIOR_FIELDS = ("shrinkage", "precision", "noise", "latent_ard")


def _build_hp(priors_override: Dict[str, Dict[str, Any]]):
    """Construct a :class:`cling.CLINGHyperparameters` with overrides.

    ``priors_override`` is a (possibly partial) nested dict of the form
    ``{section: {field: value, ...}, ...}`` where ``section`` is one of
    ``shrinkage / precision / noise / latent_ard``. Any field absent
    from ``priors_override`` retains the dataclass default. Unknown
    sections raise ``ValueError``; unknown fields within a section
    propagate as ``TypeError`` from the dataclass constructor (loud
    failure is better than silent drop).
    """
    import cling  # local import: keep top-of-module light

    bad = set(priors_override) - set(_PRIOR_FIELDS)
    if bad:
        raise ValueError(
            f"Unknown prior section(s) {sorted(bad)} in hparams['priors']; "
            f"valid sections are {list(_PRIOR_FIELDS)}."
        )

    defaults = cling.CLINGHyperparameters()
    section_classes = {
        "shrinkage": cling.ShrinkageHyperparameters,
        "precision": cling.LocalPrecisionHyperparameters,
        "noise": cling.NoiseHyperparameters,
        "latent_ard": cling.LatentARDHyperparameters,
    }

    sections = {}
    for sec_name, sec_class in section_classes.items():
        base = getattr(defaults, sec_name)
        override = priors_override.get(sec_name, {}) or {}
        # Pull defaults out of the frozen dataclass into a fresh dict
        # we can update, then construct a new frozen instance.
        merged = dataclasses.asdict(base)
        merged.update(override)
        sections[sec_name] = sec_class(**merged)

    return cling.CLINGHyperparameters(**sections)


def _resolved_priors_dict(hp) -> Dict[str, Dict[str, Any]]:
    """Convert a :class:`CLINGHyperparameters` into a plain nested dict."""
    return {sec: dataclasses.asdict(getattr(hp, sec)) for sec in _PRIOR_FIELDS}


class ClingAdapter(MethodAdapter):
    """Adapter for CLING and its three variants."""

    def fit(
        self,
        data: Dict[str, np.ndarray],
        K_max: int,
        hparams: Dict[str, Any],
        seed: int,
    ) -> MethodResult:
        import cling

        variant = hparams.get("variant", "cling")
        views: List[np.ndarray] = [data[k] for k in sorted(data.keys())]

        # The library resolves shrinkage and convergence for automatic fits.
        # Explicit benchmark settings take precedence.
        _n_samples = int(views[0].shape[0]) if views else 0
        _cref_in = str(hparams.get("convergence_ref", "auto"))
        _auto = (_cref_in == "auto")
        _pd = cling.paper_defaults_for_n(_n_samples) if _auto else None

        priors_override: Optional[Dict[str, Dict[str, Any]]] = hparams.get("priors")
        if _auto and priors_override is None:
            # No explicit prior supplied: take the N-adaptive shrinkage.
            priors_override = {"shrinkage": dict(_pd["shrinkage"])}
        hp = _build_hp(priors_override) if priors_override else None
        resolved_priors = _resolved_priors_dict(hp or cling.CLINGHyperparameters())

        # Loud confirmation in the runner log. Includes the variant +
        # seed so the resolved prior can be unambiguously paired with
        # a JSONL row when reviewing logs.
        print(
            f"[cling adapter] variant={variant} seed={seed} "
            f"K_max={K_max} priors_overridden={bool(hparams.get('priors'))} "
            f"resolved_shrinkage={resolved_priors['shrinkage']}",
            flush=True,
        )
        if priors_override:
            # Hard cross-check: every value the user asked for must
            # appear in the resolved prior. Loud failure if not.
            for sec, sec_override in priors_override.items():
                resolved_sec = resolved_priors[sec]
                for k, v in (sec_override or {}).items():
                    if resolved_sec.get(k) != v:
                        raise RuntimeError(
                            f"prior override did not apply: requested "
                            f"{sec}.{k}={v} but resolved value is "
                            f"{resolved_sec.get(k)!r}"
                        )

        model = cling.build(
            views,
            K_init=int(K_max),
            variant=variant,
            init_mode=hparams.get("init_mode", "pca"),
            center=bool(hparams.get("center", True)),
            # per-VIEW RMS scaling (off by default; matches cling.build / MOFA).
            scale_views=bool(hparams.get("scale_views", False)),
            seed=int(seed),
            hp=hp,
        )
        if _auto:
            _cref = _pd["convergence_ref"]
            _cri = _pd["convergence_ref_iter"]
            _warmup = int(hparams.get("prune_warmup", _pd["prune_warmup"]))
            _cmode = str(hparams.get("convergence_mode", "slow"))
            _pt = hparams.get("prune_threshold", _pd["prune_threshold"])
            _max_iter = int(hparams.get("max_iter", 4000))
        else:
            _cref = _cref_in
            _cri = hparams.get("convergence_ref_iter")
            _warmup = int(hparams.get("prune_warmup", 100))
            _cmode = str(hparams.get("convergence_mode", "medium"))
            _pt = hparams.get("prune_threshold", 0.01)
            _max_iter = int(hparams.get("max_iter", 1000))
        if _cmode == "stability":
            _max_iter = int(hparams.get("max_iter", 48000))
            _pt = hparams.get("prune_threshold")
        prune_threshold = None if _pt is None else float(_pt)
        _cri = int(_cri) if _cri is not None else None
        print(
            f"[cling adapter] N={_n_samples} auto={_auto} "
            f"convergence_ref={_cref} convergence_ref_iter={_cri} "
            f"prune_warmup={_warmup} convergence_mode={_cmode} "
            f"prune_threshold={prune_threshold}",
            flush=True,
        )
        opts = cling.TrainingOptions(
            max_iter=_max_iter,
            convergence_mode=_cmode,
            prune_warmup=_warmup,
            prune_every=int(hparams.get("prune_every", 1)),
            prune_threshold=prune_threshold,
            convergence_ref=_cref,
            convergence_ref_iter=_cri,
            verbose=False,
        )
        fitted = cling.run(model, options=opts)

        K_eff = int(fitted.K)
        var_view = np.asarray(fitted.variance_explained_per_view())
        if K_eff > 0:
            var_kv = np.asarray(fitted.variance_explained_per_factor_view())
        else:
            var_kv = np.empty((0, len(views)))

        # Record the resolved priors in the returned hparams so they
        # survive into JSONL / parquet artefacts (under the key
        # 'resolved_priors' to avoid clobbering the input 'priors').
        out_hparams = dict(hparams)
        out_hparams["resolved_priors"] = resolved_priors
        out_hparams["resolved_convergence"] = {
            "n_samples": _n_samples,
            "auto": _auto,
            "convergence_ref": _cref,
            "convergence_ref_iter": _cri,
            "prune_warmup": _warmup,
            "convergence_mode": _cmode,
            "prune_threshold": prune_threshold,
        }

        diagnostics = fitted.training.stability
        if diagnostics is not None:
            out_hparams["resolved_convergence"].update(
                convergence_mode=fitted.training_options.convergence_mode,
                max_iter=fitted.training_options.max_iter,
                history_iterations=list(fitted.training.history_iterations),
                stop_reason=fitted.training.stop_reason,
                engine=diagnostics.get("form", diagnostics["mode"]),
            )

        return MethodResult(
            Z=np.asarray(fitted.get_factors()),
            W=[np.asarray(Wm) for Wm in fitted.get_weights()],
            K_eff=K_eff,
            K_max=int(K_max),
            var_expl_total=float(np.mean(var_view)) if var_view.size else float("nan"),
            var_expl_per_view=var_view,
            var_expl_per_factor_view=var_kv,
            elbo_history=np.asarray(fitted.training.elbo_history),
            K_history=np.asarray(fitted.training.K_history),
            n_iterations=int(fitted.training.n_iterations),
            final_elbo=float(fitted.training.final_elbo),
            converged=bool(fitted.training.converged),
            method=self.name,
            seed=int(seed),
            hparams=out_hparams,
            success=True,
        )
