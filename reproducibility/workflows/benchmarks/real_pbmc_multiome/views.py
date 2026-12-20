"""Load the paired assay matrices and apply the shared retention rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .artifact_utils import sha256_file, sha256_strings


def load_views(proc_dir: Path, view_order):
    """Load aligned cell-by-feature NPZ views and reject true missingness."""
    by_name = {
        path.stem[len("view_") :]: path
        for path in proc_dir.glob("view_*.npz")
    }
    if not by_name:
        raise SystemExit(f"no view_*.npz in {proc_dir}; run 01_prepare_pbmc_multiome.py")
    expected = [str(view) for view in view_order]
    if set(by_name) != set(expected):
        raise SystemExit(
            f"prepared views {sorted(by_name)} differ from configured views {expected}"
        )
    paths = [by_name[view] for view in expected]

    data, feature_meta, dimensions, input_files = {}, {}, {}, {}
    samples = None
    for path in paths:
        name = path.stem[len("view_") :]
        with np.load(path, allow_pickle=False) as payload:
            required = {"X", "samples", "features"}
            missing = required.difference(payload.files)
            if missing:
                raise SystemExit(f"{path} lacks required arrays: {sorted(missing)}")
            x = np.asarray(payload["X"], dtype=float)
            current_samples = np.asarray(payload["samples"]).astype(str)
            labels = np.asarray(payload["features"]).astype(str)
            feature_ids = (
                np.asarray(payload["feature_ids"]).astype(str)
                if "feature_ids" in payload.files
                else labels.copy()
            )
            feature_names = (
                np.asarray(payload["feature_names"]).astype(str)
                if "feature_names" in payload.files
                else labels.copy()
            )

        expected_shape = (len(current_samples), len(labels))
        if x.ndim != 2 or x.shape != expected_shape:
            raise SystemExit(
                f"inconsistent arrays in {path}: X={x.shape}, "
                f"samples={len(current_samples)}, features={len(labels)}"
            )
        if not (len(feature_ids) == len(feature_names) == len(labels)):
            raise SystemExit(f"feature metadata lengths differ in {path}")
        if samples is None:
            samples = current_samples
        elif not np.array_equal(samples, current_samples):
            raise SystemExit(f"sample order in {path} differs from the first view")
        n_bad = int((~np.isfinite(x)).sum())
        if n_bad:
            raise SystemExit(
                f"{path} contains {n_bad} NaN/Inf entries. This benchmark was verified "
                "as fully paired, so no method-specific imputation is allowed. Re-run "
                "02_check_missingness.py and inspect preprocessing."
            )
        data[name] = x
        feature_meta[name] = {
            "ids": feature_ids,
            "names": feature_names,
            "labels": labels,
            "ids_sha256": sha256_strings(feature_ids),
            "names_sha256": sha256_strings(feature_names),
            "labels_sha256": sha256_strings(labels),
        }
        dimensions[name] = int(x.shape[1])
        input_files[name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": int(path.stat().st_size),
        }

    assert samples is not None
    manifest_path = proc_dir / "manifest.json"
    input_provenance = {
        "processed_dir": str(proc_dir.resolve()),
        "views": input_files,
        "manifest_path": str(manifest_path.resolve()) if manifest_path.exists() else None,
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else None,
    }
    return data, samples, feature_meta, dimensions, input_provenance


def keep_mask(var_kv, threshold: float = 0.01, min_factors: int = 1) -> np.ndarray:
    """Keep factor k when it explains at least ``threshold`` in any view."""
    r2 = np.asarray(var_kv, dtype=float)
    if r2.ndim == 1:
        r2 = r2[:, None]
    if r2.ndim != 2:
        raise ValueError(f"expected a K x M variance array, got shape {r2.shape}")
    if r2.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    if not np.isfinite(r2).all():
        raise ValueError("per-factor variance contains NaN/Inf")
    if not np.isfinite(threshold) or float(threshold) < 0:
        raise ValueError("threshold must be finite and non-negative")
    if int(min_factors) < 1:
        raise ValueError("min_factors must be at least one")
    keep = (r2 >= float(threshold)).any(axis=1)
    if int(keep.sum()) < int(min_factors):
        # Factor index is the deterministic tie-breaker.
        order = np.lexsort((np.arange(r2.shape[0]), -r2.max(axis=1)))
        keep = np.zeros(r2.shape[0], dtype=bool)
        keep[order[: min(int(min_factors), r2.shape[0])]] = True
    return keep
