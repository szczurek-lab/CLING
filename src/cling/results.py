"""Containers for fitted models and training summaries."""

from __future__ import annotations

import dataclasses
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import __version__
from .config import (
    CLINGHyperparameters,
    LatentARDHyperparameters,
    LocalPrecisionHyperparameters,
    NoiseHyperparameters,
    ShrinkageHyperparameters,
    TrainingOptions,
)

# Recognised model identifiers used by snapshots.
_VARIANT_BY_CLASS = {
    "CLINGModel": "CLING",
    "CLINGModelMGP": "CLING-MGP",
    "CLINGModelARD": "CLING-ARD",
    "CLINGModelPooling": "cling_pooling",
}


def _safe_version(pkg_name: str) -> Optional[str]:
    """Look up a package version without raising if it isn't installed.

    Used in the metadata blob so that a Cling environment missing an
    optional third-party package can still load a snapshot that was
    saved on a richer environment.
    """
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return None


def _hp_to_dict(hp: Optional[CLINGHyperparameters]) -> Optional[Dict[str, Any]]:
    """Serialise a :class:`CLINGHyperparameters` instance to a JSON-able dict.

    The hyperparameter bundle is a nested frozen dataclass; ``asdict``
    walks the tree and returns a plain ``dict`` of floats keyed by the
    field names declared on each sub-dataclass. The ``latent_ard``
    sub-bundle is included automatically (added in the group-aware
    iteration).
    """
    if hp is None:
        return None
    return dataclasses.asdict(hp)


def _hp_from_dict(d: Optional[Dict[str, Any]]) -> Optional[CLINGHyperparameters]:
    """Reverse of :func:`_hp_to_dict`. Returns ``None`` on missing input.

    Reads back every sub-bundle including ``latent_ard`` when present.
    Archives saved by pre-grouping versions of the package will not
    have a ``latent_ard`` key; in that case we fall back to the default
    :class:`LatentARDHyperparameters`, which matches the no-η behaviour
    those archives were trained under.
    """
    if not d:
        return None
    latent_ard_d = d.get("latent_ard")
    if latent_ard_d:
        latent_ard = LatentARDHyperparameters(**latent_ard_d)
    else:
        # Old archive without the latent_ard slot: use the default.
        # This is safe because such archives were trained without η
        # wired in, so the value here has no fit-side effect.
        latent_ard = LatentARDHyperparameters()
    return CLINGHyperparameters(
        shrinkage=ShrinkageHyperparameters(**d["shrinkage"]),
        precision=LocalPrecisionHyperparameters(**d["precision"]),
        noise=NoiseHyperparameters(**d["noise"]),
        latent_ard=latent_ard,
    )


def _training_options_to_dict(
    opts: Optional[TrainingOptions],
) -> Optional[Dict[str, Any]]:
    if opts is None:
        return None
    return dataclasses.asdict(opts)


def _training_options_from_dict(
    d: Optional[Dict[str, Any]],
) -> Optional[TrainingOptions]:
    if not d:
        return None
    # ``TrainingOptions.__post_init__`` validates the values, so loading
    # an archive saved by a slightly-different version of the codebase
    # with bogus fields will surface a clean ``ValueError`` rather than
    # silently corrupting the reproduction.
    return TrainingOptions(**d)


@dataclass(frozen=True)
class TrainingSummary:
    """Training diagnostics. Index ELBO and K values by history_iterations.

    The stability rule records 250-sweep checkpoints and a final partial
    interval, if present. Legacy fits record every sweep. The count in
    n_iterations is always the number of completed sweeps.
    """

    n_iterations: int
    final_elbo: float
    converged: bool
    elbo_history: Tuple[float, ...] = field(default_factory=tuple)
    K_history: Tuple[int, ...] = field(default_factory=tuple)
    stability: Optional[Dict[str, Any]] = field(default=None, compare=False, repr=False)

    @property
    def history_iterations(self) -> Tuple[int, ...]:
        """One-based sweep number for each saved ELBO and K value."""
        if self.stability is None:
            return tuple(range(1, len(self.elbo_history) + 1))
        return tuple(int(row[0]) for row in self.stability["log"])

    @property
    def stop_reason(self) -> str:
        """Distinguish a qualifying stop from exhaustion of the sweep budget."""
        if self.stability is not None:
            return self.stability["reason"]
        return "elbo" if self.converged else "cap"


@dataclass
class FittedSnapshot:
    """Post-training read-only view of a fitted model.

    Holds the inferred factors / weights and cached variance-explained
    matrices. Supports the same accessor surface as the live model classes
    so user code is uniform across ``cling.fit(...)`` and ``FittedModel.load(...)``.
    Does NOT support continued training.

    Group fields (``group_names``, ``group_ix``, ``G``) are populated when
    the original fit used grouped data and default to ``None`` /
    ``1`` / ``None`` otherwise. The η posterior parameters (``eta_vi_a``
    and ``eta_vi_b``, both shape ``(G, K)``) are populated when the
    original fit had ``ard_factors`` resolved to ``True`` (which is the
    auto default at ``G > 1``); they are ``None`` otherwise. The
    ``R2_factor_view_group`` field carries the per-(factor, group,
    view) R² array of shape ``(K, G, M)`` whenever the archive was
    written by a group-aware build of the package; older archives
    (pre-grouping) leave it ``None``.
    """

    Z: np.ndarray
    W: List[np.ndarray]
    view_names: Tuple[str, ...]
    variant: str
    R2_view: np.ndarray
    R2_factor: np.ndarray
    R2_factor_view: np.ndarray
    # Group metadata; populated for grouped fits only.
    G: int = 1
    group_ix: Optional[np.ndarray] = None
    group_names: Optional[Tuple[str, ...]] = None
    # η posterior (Gamma) parameters, shape ``(G, K)`` when present.
    eta_vi_a: Optional[np.ndarray] = None
    eta_vi_b: Optional[np.ndarray] = None
    # Per-(factor, group, view) R², shape ``(K, G, M)``. Always saved
    # by group-aware builds; defaults to ``None`` for archives written
    # before this field was introduced.
    R2_factor_view_group: Optional[np.ndarray] = None

    @property
    def K(self) -> int:
        return int(self.Z.shape[1])

    @property
    def N(self) -> int:
        return int(self.Z.shape[0])

    @property
    def M(self) -> int:
        return len(self.W)

    @property
    def D(self) -> List[int]:
        return [int(w.shape[0]) for w in self.W]

    # --- accessors (mirror the live model API) ------------------------
    def get_factors(self) -> np.ndarray:
        return self.Z

    def get_weights(self, view: Optional[int] = None):
        if view is None:
            return list(self.W)
        return self.W[view]

    def reconstruct(self, view: Optional[int] = None):
        if view is None:
            return [self.Z @ wm.T for wm in self.W]
        return self.Z @ self.W[view].T

    def variance_explained_per_view(self) -> np.ndarray:
        return self.R2_view

    def variance_explained_per_factor(self) -> np.ndarray:
        return self.R2_factor

    def variance_explained_per_factor_view(self) -> np.ndarray:
        return self.R2_factor_view

    def variance_explained_per_factor_view_group(self) -> Optional[np.ndarray]:
        """Return the persisted ``(K, G, M)`` R² array, or ``None`` for old archives.

        Snapshots written by pre-grouping builds of the package don't
        carry this field, so callers should handle the ``None`` case.
        Snapshots written by group-aware builds (this iteration onward)
        always carry it, even at ``G = 1`` — at G=1 the array has
        shape ``(K, 1, M)`` and squeezing its group axis recovers
        :attr:`R2_factor_view` bit-identically.
        """
        return self.R2_factor_view_group


@dataclass
class FittedModel:
    """Post-training container exposing factors, loadings, and diagnostics.

    Reproducibility metadata
    ------------------------
    Fields beyond ``model``, ``training``, and ``seed`` carry enough
    state to reproduce the original fit exactly from a saved archive
    (subject to BLAS-dispatch determinism, which is true on a given
    machine):

    * ``K_init``           - initial number of factors before pruning
    * ``init_mode``        - 'pca' or 'random'
    * ``center``           - whether per-feature centering was applied
    * ``scale_views``      - whether per-view RMS scaling was applied
    * ``training_options`` - the :class:`TrainingOptions` instance used
    * ``hp``               - the :class:`CLINGHyperparameters` bundle
    * ``center_groups``    - per-group centering flag (no-op at ``G=1``)
    * ``ard_factors``      - resolved Boolean (None at construction time
                             is replaced by the auto-resolution outcome:
                             ``True`` iff ``G > 1``)
    * ``groups``           - the user-supplied group label sequence,
                             stored as a tuple for serialisability;
                             ``None`` when no groups were passed

    All fields default to ``None`` so old code that constructs
    ``FittedModel`` directly without these still works; ``cling.fit``
    populates them automatically. Archives saved by older versions of
    the package load with ``None`` in the missing slots.
    """

    # The held model is either a live ``CLINGModel*`` instance or a
    # :class:`FittedSnapshot` after :meth:`load`. These do not share a base
    # class, so the field is typed as ``Any`` and forwarded through the
    # accessor methods below.
    model: Any
    training: TrainingSummary
    seed: Optional[int] = None
    K_init: Optional[int] = None
    init_mode: Optional[str] = None
    center: Optional[bool] = None
    scale_views: Optional[bool] = None
    training_options: Optional[TrainingOptions] = None
    hp: Optional[CLINGHyperparameters] = None
    # Group-aware metadata (filled by ``from_model`` and ``load``).
    groups: Optional[Tuple[Any, ...]] = None
    center_groups: Optional[bool] = None
    ard_factors: Optional[bool] = None

    @property
    def K(self) -> int:
        return int(self.model.K)

    @property
    def M(self) -> int:
        return int(self.model.M)

    @property
    def N(self) -> int:
        return int(self.model.N)

    @property
    def D(self) -> List[int]:
        return list(self.model.D)

    @property
    def G(self) -> int:
        """Number of groups in the fitted dataset (``1`` for ungrouped)."""
        return int(getattr(self.model, "G", 1))

    @property
    def view_names(self) -> Tuple[str, ...]:
        """Human-readable names for the views.

        Sourced from the underlying :class:`MultiviewDataset` for live models
        and from the persisted snapshot for loaded models. Falls back to
        ``('view_0', 'view_1', ...)`` if not set.
        """
        # Live model with a dataset.
        ds = getattr(self.model, "dataset", None)
        if ds is not None and getattr(ds, "view_names", None) is not None:
            return tuple(ds.view_names)
        # Snapshot from .load().
        names = getattr(self.model, "view_names", None)
        if names is not None:
            return tuple(names)
        return tuple(f"view_{m}" for m in range(self.M))

    @property
    def group_names(self) -> Optional[Tuple[str, ...]]:
        """Canonical group names from the fitted dataset, or ``None`` at ``G=1``.

        Returns ``None`` when ``G == 1`` (single-group / no-groups case)
        because callers typically want to special-case that — the auto-
        generated ``('group_0',)`` placeholder isn't meaningful. Returns
        the actual labels otherwise.
        """
        if self.G <= 1:
            return None
        ds = getattr(self.model, "dataset", None)
        if ds is not None and getattr(ds, "group_names", None) is not None:
            return tuple(ds.group_names)
        snap_names = getattr(self.model, "group_names", None)
        if snap_names is not None:
            return tuple(snap_names)
        return None

    # --- factor / weight accessors -----------------------------------
    def get_factors(self) -> np.ndarray:
        return self.model.get_factors()

    def get_weights(self, view: Optional[int] = None):
        return self.model.get_weights(view)

    def reconstruct(self, view: Optional[int] = None):
        return self.model.reconstruct(view)

    # --- variance explained ------------------------------------------
    def variance_explained_per_view(self) -> np.ndarray:
        return self.model.variance_explained_per_view()

    def variance_explained_per_factor(self) -> np.ndarray:
        return self.model.variance_explained_per_factor()

    def variance_explained_per_factor_view(self) -> np.ndarray:
        return self.model.variance_explained_per_factor_view()

    def variance_explained_per_factor_view_group(self) -> Optional[np.ndarray]:
        """Per-(factor, group, view) R² array of shape ``(K, G, M)``.

        Returns ``None`` only when the underlying model is a snapshot
        loaded from a pre-grouping archive that doesn't carry this
        array. Live models and snapshots written by group-aware
        builds always return a populated array.

        Useful as a per-group diagnostic: a factor that is "globally
        marginal" (low overall R²) can still load strongly within a
        single group, and that cell ``R2_kgm[k, g, m]`` makes the
        per-group signature visible.
        """
        return self.model.variance_explained_per_factor_view_group()

    # --- factor selection ---------------------------------------------
    def active_factor_mask(self, epsilon: float = 0.01) -> np.ndarray:
        """Select factors reaching epsilon in any group and view.

        Loaded snapshots predating group-aware R² use their saved view scores.
        """
        from .inference import find_inactive_factors

        r2 = self.variance_explained_per_factor_view_group()
        if r2 is None:
            r2 = self.variance_explained_per_factor_view()
        return ~find_inactive_factors(np.asarray(r2), epsilon)

    def n_active_factors(self, epsilon: float = 0.01, min_factors: int = 1) -> int:
        """Count retained factors with the public release's reporting floor."""
        return max(int(self.active_factor_mask(epsilon).sum()), int(min_factors))

    # --- η posterior --------------------------------------------------
    def get_eta(self) -> Optional[np.ndarray]:
        """Return the posterior mean ``E[η_{g, k}]`` of shape ``(G, K)``, or ``None``.

        Returns ``None`` if the original fit did not wire in the
        group-factor ARD precision (i.e. ``ard_factors`` resolved to
        ``False``, which is the default at ``G = 1``).

        Useful as a per-group, per-factor diagnostic: a high value
        indicates strong shrinkage of Z column ``k`` in group ``g``
        (so factor ``k`` is weakly active in that group), while a value
        near 1 indicates the prior is roughly N(0, 1) and the factor
        is freely active there.
        """
        # Live model.
        eta_node = getattr(self.model, "eta", None)
        if eta_node is not None:
            return np.asarray(eta_node.E_eta)
        # Snapshot.
        a = getattr(self.model, "eta_vi_a", None)
        b = getattr(self.model, "eta_vi_b", None)
        if a is not None and b is not None:
            return np.asarray(a) / np.asarray(b)
        return None

    @classmethod
    def from_model(
        cls,
        model: Any,
        summary: TrainingSummary,
        *,
        seed: Optional[int] = None,
        K_init: Optional[int] = None,
        init_mode: Optional[str] = None,
        training_options: Optional[TrainingOptions] = None,
    ) -> FittedModel:
        """Construct from a live model.

        Auto-pulls ``hp`` from ``model.hp`` and the preprocessing flags
        ``center`` / ``scale_views`` from ``model.dataset`` so the
        caller doesn't have to thread them through. Snapshots from
        :meth:`load` don't have a live dataset; the caller of
        :meth:`load` is responsible for setting those fields directly
        from the persisted metadata.

        Group-aware metadata (``groups``, ``center_groups``, and the
        *resolved* ``ard_factors``) is auto-pulled from the dataset and
        from the presence/absence of ``model.eta``:

        * ``groups`` is the original label tuple stored on the dataset
          (``None`` if the dataset was constructed without groups).
        * ``center_groups`` is the flag the dataset was built with.
        * ``ard_factors`` is the *resolved* value — ``True`` iff
          ``model.eta is not None`` — rather than the user input,
          which may have been ``None`` (auto) at build time.
        """
        ds = getattr(model, "dataset", None)
        center = getattr(ds, "center", None) if ds is not None else None
        scale_views = getattr(ds, "scale_views", None) if ds is not None else None

        # Group-aware fields. ``ard_factors`` is recorded as the
        # *resolved* value (presence of an Eta node) so saved archives
        # are unambiguous even when the caller passed ``None`` (auto).
        groups_raw = getattr(ds, "groups", None) if ds is not None else None
        groups_tuple: Optional[Tuple[Any, ...]] = (
            tuple(groups_raw) if groups_raw is not None else None
        )
        center_groups = (
            getattr(ds, "center_groups", None) if ds is not None else None
        )
        ard_factors_resolved = getattr(model, "eta", None) is not None

        return cls(
            model=model,
            training=summary,
            seed=seed,
            K_init=K_init,
            init_mode=init_mode,
            center=center,
            scale_views=scale_views,
            training_options=training_options,
            hp=getattr(model, "hp", None),
            groups=groups_tuple,
            center_groups=center_groups,
            ard_factors=ard_factors_resolved,
        )

    # --- persistence --------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Persist the fitted model to a ``.npz`` archive.

        Saved contents
        --------------
        Arrays:
          * ``Z``                      - factors of shape ``(N, K)``
          * ``W_<m>``                  - per-view loadings of shape ``(D_m, K)``
          * ``R2_view``,
            ``R2_factor``,
            ``R2_factor_view``         - variance-explained matrices
          * ``R2_factor_view_group``   - per-(factor, group, view) R²
                                         of shape ``(K, G, M)``. At ``G = 1``
                                         ``R2_factor_view_group[:, 0, :]``
                                         equals ``R2_factor_view`` bit-
                                         identically; the array is saved
                                         in either case so loaded snapshots
                                         have a uniform group-aware
                                         interface.
          * ``elbo_history``,
            ``K_history``              - training trace
          * ``group_ix``               - ``(N,)`` int group index (when ``G > 1``)
          * ``eta_vi_a``,
            ``eta_vi_b``               - η posterior Gamma parameters
                                         ``(G, K)`` when ``ard_factors`` resolved
                                         to ``True``

        JSON metadata blob (``metadata_json``) covering:
          * variant, view names, K, K_init, M, N, D, seed
          * init_mode (PCA / random)
          * preprocessing flags: center, scale_views; plus the
            per-view scale factors (``view_scales``) if available
          * full ``CLINGHyperparameters`` bundle (all gamma priors,
            including ``latent_ard``)
          * full ``TrainingOptions`` (max_iter, convergence_mode, prune
            schedule, verbose flag)
          * training summary (n_iterations, final_elbo, converged)
          * group-aware metadata: G, groups, group_names,
            center_groups, ard_factors (resolved)
          * environment fingerprint: cling / numpy / scipy / python
            versions, plus an ISO-8601 UTC ``saved_at`` timestamp

        The archive captures the *results* of training plus enough
        provenance to reproduce the fit from scratch on the same
        machine (modulo BLAS-dispatch determinism). It does not
        capture the internal variational state of nodes other than η;
        use :meth:`load` to read it back as a read-only snapshot.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")

        Z = np.asarray(self.get_factors())
        W = self.get_weights()
        R2_view = np.asarray(self.variance_explained_per_view())
        R2_factor = np.asarray(self.variance_explained_per_factor())
        R2_factor_view = np.asarray(self.variance_explained_per_factor_view())
        # Always available on live models and group-aware snapshots; may
        # return None when re-saving a snapshot that was originally
        # loaded from a pre-grouping archive.
        r2_kgm_raw = self.variance_explained_per_factor_view_group()
        R2_factor_view_group: Optional[np.ndarray] = (
            np.asarray(r2_kgm_raw) if r2_kgm_raw is not None else None
        )

        # Detect variant from the live model class, falling back to the
        # snapshot's ``variant`` attribute when re-saving a loaded model.
        variant = _VARIANT_BY_CLASS.get(
            type(self.model).__name__,
            getattr(self.model, "variant", "unknown"),
        )
        view_names: Optional[List[str]] = None
        view_scales: Optional[List[Optional[float]]] = None
        if hasattr(self.model, "dataset") and self.model.dataset is not None:
            view_names = list(self.model.dataset.view_names)
            # The dataset stores per-view scale factors only when
            # ``scale_views=True`` and the view was non-degenerate;
            # ``None`` entries are preserved for round-trippability.
            raw_scales = getattr(self.model.dataset, "view_scales", None)
            if raw_scales is not None:
                view_scales = [
                    float(s) if s is not None else None for s in raw_scales
                ]
        elif hasattr(self.model, "view_names"):
            view_names = list(self.model.view_names)

        # Group-aware metadata. ``group_names`` is recorded so loaded
        # snapshots can present human-readable labels without needing
        # the original ``groups`` tuple (which may be very long for
        # large N).
        G = self.G
        group_names_list: Optional[List[str]] = None
        ds = getattr(self.model, "dataset", None)
        if ds is not None and getattr(ds, "group_names", None) is not None:
            group_names_list = [str(name) for name in ds.group_names]
        elif getattr(self.model, "group_names", None) is not None:
            group_names_list = [str(name) for name in self.model.group_names]
        # JSON cannot serialise arbitrary objects in self.groups, so
        # stringify each label. The canonical integer index lives in
        # the array section as ``group_ix``.
        groups_for_json: Optional[List[str]] = None
        if self.groups is not None:
            groups_for_json = [str(g) for g in self.groups]

        metadata = {
            # Identity
            "cling_version": __version__,
            "variant": variant,
            "view_names": view_names,
            # Sizes (post-pruning K)
            "K": self.K,
            "K_init": self.K_init,
            "M": self.M,
            "N": self.N,
            "D": list(self.D),
            # Reproducibility levers: enough to call ``cling.fit`` again
            # with the same arguments and reproduce the trajectory.
            "seed": self.seed,
            "init_mode": self.init_mode,
            "center": self.center,
            "scale_views": self.scale_views,
            "view_scales": view_scales,
            "hp": _hp_to_dict(self.hp),
            "training_options": _training_options_to_dict(self.training_options),
            # Group-aware fields. ``ard_factors`` is the *resolved*
            # Boolean; archives are unambiguous and load without
            # consulting the dataset for the auto-resolution rule.
            "G": G,
            "groups": groups_for_json,
            "group_names": group_names_list,
            "center_groups": self.center_groups,
            "ard_factors": self.ard_factors,
            # Outcome
            "training": {
                "n_iterations": self.training.n_iterations,
                "final_elbo": self.training.final_elbo,
                "converged": self.training.converged,
                "stability": self.training.stability,
            },
            # Environment fingerprint - lets the next reader see
            # exactly which library versions produced this archive
            # before deciding whether to trust a bit-exact reproduction.
            "library_versions": {
                "cling": __version__,
                "numpy": _safe_version("numpy"),
                "scipy": _safe_version("scipy"),
                "python": sys.version.split()[0],
            },
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }

        arrays: dict[str, np.ndarray] = {
            "Z": Z,
            "R2_view": R2_view,
            "R2_factor": R2_factor,
            "R2_factor_view": R2_factor_view,
            "elbo_history": np.asarray(self.training.elbo_history, dtype=float),
            "K_history": np.asarray(self.training.K_history, dtype=int),
            "metadata_json": np.asarray(json.dumps(metadata)),
        }
        for m, Wm in enumerate(W):
            arrays[f"W_{m}"] = np.asarray(Wm)

        # Persist the per-(factor, group, view) R² whenever it's
        # available (always for live fits and group-aware snapshots).
        # The conditional handles the edge case of re-saving a snapshot
        # that was originally loaded from a pre-grouping archive and so
        # doesn't carry the array.
        if R2_factor_view_group is not None:
            arrays["R2_factor_view_group"] = R2_factor_view_group

        # Persist the group index when the fit actually used multiple
        # groups; at G=1 it's a trivial all-zeros array and adds no value.
        if G > 1:
            group_ix_arr: Optional[np.ndarray] = None
            if ds is not None and getattr(ds, "group_ix", None) is not None:
                group_ix_arr = np.asarray(ds.group_ix, dtype=np.int64)
            elif getattr(self.model, "group_ix", None) is not None:
                group_ix_arr = np.asarray(self.model.group_ix, dtype=np.int64)
            if group_ix_arr is not None:
                arrays["group_ix"] = group_ix_arr

        # Persist the η posterior when wired. We save the variational
        # parameters (vi_a, vi_b) rather than just E[η] = a / b so a
        # loader can reconstruct the full posterior — variance,
        # E[log η], etc. — not just the mean.
        eta_node = getattr(self.model, "eta", None)
        if eta_node is not None:
            arrays["eta_vi_a"] = np.asarray(eta_node.vi_a, dtype=float)
            arrays["eta_vi_b"] = np.asarray(eta_node.vi_b, dtype=float)

        # numpy's stub types ``**kwds`` for savez_compressed too strictly;
        # the runtime contract accepts any array-like values keyed by name.
        np.savez_compressed(path, **arrays)  # type: ignore[arg-type]
        return path

    @classmethod
    def load(cls, path: str | Path) -> FittedModel:
        """Reconstruct a :class:`FittedModel` from a ``.npz`` archive.

        Reproducibility metadata (``K_init``, ``init_mode``, ``center``,
        ``scale_views``, ``hp``, ``training_options``, group fields)
        is read when present and silently defaulted to ``None`` for
        older archives. Library-version fields are read into the
        metadata dict only; they do not block loading on a version
        mismatch.

        The returned ``.model`` is a :class:`FittedSnapshot`: it supports
        :meth:`get_factors`, :meth:`get_weights`, :meth:`reconstruct`, and
        the variance-explained accessors, plus :meth:`get_eta` when the
        original fit wired in the η node.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")

        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"]))
            Z = np.asarray(data["Z"])
            M = int(metadata["M"])
            W = [np.asarray(data[f"W_{m}"]) for m in range(M)]
            R2_view = np.asarray(data["R2_view"])
            R2_factor = np.asarray(data["R2_factor"])
            R2_factor_view = np.asarray(data["R2_factor_view"])
            elbo_history = tuple(np.asarray(data["elbo_history"]).tolist())
            K_history = tuple(int(k) for k in np.asarray(data["K_history"]).tolist())
            # Optional group / η arrays. ``np.load`` exposes these via
            # ``data.files``; we check membership before reading so
            # older archives without them still load cleanly.
            files = set(data.files)
            group_ix_loaded: Optional[np.ndarray] = (
                np.asarray(data["group_ix"], dtype=np.int64)
                if "group_ix" in files
                else None
            )
            eta_vi_a_loaded: Optional[np.ndarray] = (
                np.asarray(data["eta_vi_a"], dtype=float)
                if "eta_vi_a" in files
                else None
            )
            eta_vi_b_loaded: Optional[np.ndarray] = (
                np.asarray(data["eta_vi_b"], dtype=float)
                if "eta_vi_b" in files
                else None
            )
            R2_factor_view_group_loaded: Optional[np.ndarray] = (
                np.asarray(data["R2_factor_view_group"], dtype=float)
                if "R2_factor_view_group" in files
                else None
            )

        view_names = metadata.get("view_names")
        if view_names is None:
            view_names = tuple(f"view_{m}" for m in range(M))
        else:
            view_names = tuple(view_names)

        # Group-aware metadata, defaulting to the no-groups case for
        # older archives that don't carry these keys.
        G_meta = int(metadata.get("G", 1))
        group_names_meta = metadata.get("group_names")
        group_names_tup: Optional[Tuple[str, ...]] = (
            tuple(group_names_meta) if group_names_meta is not None else None
        )
        groups_meta = metadata.get("groups")
        groups_tup: Optional[Tuple[Any, ...]] = (
            tuple(groups_meta) if groups_meta is not None else None
        )
        center_groups_val = metadata.get("center_groups")
        center_groups = (
            bool(center_groups_val) if center_groups_val is not None else None
        )
        ard_factors_val = metadata.get("ard_factors")
        ard_factors = bool(ard_factors_val) if ard_factors_val is not None else None

        snap = FittedSnapshot(
            Z=Z,
            W=W,
            view_names=view_names,
            variant=str(metadata.get("variant", "unknown")),
            R2_view=R2_view,
            R2_factor=R2_factor,
            R2_factor_view=R2_factor_view,
            G=G_meta,
            group_ix=group_ix_loaded,
            group_names=group_names_tup,
            eta_vi_a=eta_vi_a_loaded,
            eta_vi_b=eta_vi_b_loaded,
            R2_factor_view_group=R2_factor_view_group_loaded,
        )

        summary_dict = metadata.get("training", {})
        summary = TrainingSummary(
            n_iterations=int(summary_dict.get("n_iterations", len(elbo_history))),
            final_elbo=float(
                summary_dict.get(
                    "final_elbo", elbo_history[-1] if elbo_history else float("nan")
                )
            ),
            converged=bool(summary_dict.get("converged", False)),
            elbo_history=elbo_history,
            K_history=K_history,
            stability=summary_dict.get("stability"),
        )

        # Reproducibility fields. Defaults to ``None`` when loading an
        # older archive that doesn't carry them.
        K_init_val = metadata.get("K_init")
        K_init = int(K_init_val) if K_init_val is not None else None
        init_mode = metadata.get("init_mode")
        if init_mode is not None:
            init_mode = str(init_mode)
        center_val = metadata.get("center")
        center = bool(center_val) if center_val is not None else None
        scale_views_val = metadata.get("scale_views")
        scale_views = bool(scale_views_val) if scale_views_val is not None else None

        return cls(
            model=snap,
            training=summary,
            seed=metadata.get("seed"),
            K_init=K_init,
            init_mode=init_mode,
            center=center,
            scale_views=scale_views,
            training_options=_training_options_from_dict(
                metadata.get("training_options")
            ),
            hp=_hp_from_dict(metadata.get("hp")),
            groups=groups_tup,
            center_groups=center_groups,
            ard_factors=ard_factors,
        )


__all__ = ["FittedModel", "FittedSnapshot", "TrainingSummary"]
