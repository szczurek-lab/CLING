#!/usr/bin/env python3
"""Prepare the 10x PBMC Multiome dataset for the CLING full-data benchmark.

The filtered Cell Ranger ARC MEX matrix contains two paired feature types over
the same barcodes: ``Gene Expression`` and ``Peaks``. This script creates two
cell-by-feature views with 2,000 features each:

* RNA: counts per 10,000, log1p, top variance, z-score.
* ATAC: TF-IDF, top variance, z-score.

Zero counts remain observations. They are not converted to NaN and are not
median-imputed. A zero-library cell for one modality is structural missingness;
by default its complete processed row is set to NaN so mask-aware models can
handle it explicitly. Use ``02_check_missingness.py`` to quantify the result.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from artifact_utils import atomic_savez, atomic_write_text, sha256_file, sha256_strings

DATASET_NAME = "10x Multiome PBMC, healthy donor, no cell sorting (10k)"
DATASET_PAGE = (
    "https://www.10xgenomics.com/datasets/"
    "pbmc-from-a-healthy-donor-no-cell-sorting-10-k-1-standard-2-0-0"
)
EXPECTED_TYPES = ("Gene Expression", "Peaks")


def _find_one(root: Path, names: tuple[str, ...]) -> Path:
    hits = sorted(p for name in names for p in root.rglob(name))
    if len(hits) != 1:
        raise SystemExit(
            f"expected exactly one of {names} below {root}, found {len(hits)}: {hits}"
        )
    return hits[0]


def _open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open("r")


def locate_mex(raw_dir: Path) -> tuple[Path, Path, Path]:
    matrix = _find_one(raw_dir, ("matrix.mtx", "matrix.mtx.gz"))
    features = _find_one(raw_dir, ("features.tsv", "features.tsv.gz"))
    barcodes = _find_one(raw_dir, ("barcodes.tsv", "barcodes.tsv.gz"))
    return matrix, features, barcodes


def read_features(path: Path) -> pd.DataFrame:
    with _open_text(path) as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if line.strip()]
    if not rows or min(len(row) for row in rows) < 3:
        raise SystemExit(f"{path} is not a 10x features.tsv file with >=3 columns")
    return pd.DataFrame(
        {
            "feature_id": [row[0] for row in rows],
            "feature_name": [row[1] for row in rows],
            "feature_type": [row[2] for row in rows],
        }
    )


def read_barcodes(path: Path) -> np.ndarray:
    with _open_text(path) as handle:
        values = [line.strip().split("\t")[0] for line in handle if line.strip()]
    return np.asarray(values, dtype=str)


def read_mex(raw_dir: Path):
    matrix_path, features_path, barcodes_path = locate_mex(raw_dir)
    with (
        gzip.open(matrix_path, "rb")
        if matrix_path.suffix == ".gz"
        else matrix_path.open("rb")
    ) as matrix_handle:
        counts = mmread(matrix_handle).tocsr()
    features = read_features(features_path)
    barcodes = read_barcodes(barcodes_path)
    if counts.shape != (len(features), len(barcodes)):
        raise SystemExit(
            "MEX dimensions do not agree: "
            f"matrix={counts.shape}, features={len(features)}, barcodes={len(barcodes)}"
        )
    if counts.data.size and (not np.isfinite(counts.data).all() or (counts.data < 0).any()):
        raise SystemExit("count matrix contains negative or non-finite stored values")
    if len(np.unique(barcodes)) != len(barcodes):
        raise SystemExit("barcodes.tsv contains duplicate cell barcodes")
    return counts.transpose().tocsr(), features, barcodes, {
        "matrix": str(matrix_path),
        "features": str(features_path),
        "barcodes": str(barcodes_path),
    }


def sparse_moments(x: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Population mean and variance, treating implicit sparse entries as zeros."""
    mean = np.asarray(x.mean(axis=0)).ravel().astype(np.float64)
    mean_sq = np.asarray(x.power(2).mean(axis=0)).ravel().astype(np.float64)
    return mean, np.maximum(mean_sq - mean * mean, 0.0)


def normalize_rna(counts: sparse.csr_matrix, target_sum: float) -> sparse.csr_matrix:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
    out = sparse.diags(scale).dot(counts).tocsr().astype(np.float64)
    out.data = np.log1p(out.data)
    return out


def normalize_atac(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    """TF-IDF with log1p IDF: tf_ij * log(1 + N/(1 + df_j))."""
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    inv_totals = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
    tf = sparse.diags(inv_totals).dot(counts).tocsr().astype(np.float64)
    detected = np.asarray((counts > 0).sum(axis=0)).ravel().astype(np.float64)
    n_observed = int((totals > 0).sum())
    idf = np.log1p(n_observed / (1.0 + detected))
    return tf.multiply(idf).tocsr()


def unique_labels(ids: np.ndarray, names: np.ndarray) -> np.ndarray:
    names = np.asarray([name if name else fid for fid, name in zip(ids, names)], dtype=str)
    duplicated = pd.Index(names).duplicated(keep=False)
    names[duplicated] = np.asarray(
        [f"{name}|{fid}" for name, fid in zip(names[duplicated], ids[duplicated])], dtype=str
    )
    return names


def select_and_scale(
    normalized: sparse.csr_matrix,
    raw_counts: sparse.csr_matrix,
    feature_ids: np.ndarray,
    feature_names: np.ndarray,
    n_features: int,
    structural_missing: np.ndarray,
):
    observed = ~structural_missing
    if int(observed.sum()) < 2:
        raise SystemExit("fewer than two cells have data for this modality")

    _, variance = sparse_moments(normalized[observed])
    labels = unique_labels(feature_ids, feature_names)
    nonconstant = np.flatnonzero(np.isfinite(variance) & (variance > 0))
    if nonconstant.size < n_features:
        raise SystemExit(
            f"requested {n_features} features, but only {nonconstant.size} have positive variance"
        )
    order = nonconstant[np.lexsort((labels[nonconstant], -variance[nonconstant]))]
    selected = order[:n_features]

    dense = normalized[:, selected].toarray().astype(np.float32, copy=False)
    mu = dense[observed].mean(axis=0, dtype=np.float64)
    sd = dense[observed].std(axis=0, ddof=1, dtype=np.float64)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    dense = ((dense - mu) / sd).astype(np.float32, copy=False)
    dense[structural_missing, :] = np.nan

    raw_selected = raw_counts[:, selected]
    detected = np.asarray((raw_selected[observed] > 0).sum(axis=0)).ravel()
    total_counts = np.asarray(raw_selected[observed].sum(axis=0)).ravel()
    feature_qc = pd.DataFrame(
        {
            "feature_id": feature_ids[selected],
            "feature_name": feature_names[selected],
            "feature_label": labels[selected],
            "selection_rank": np.arange(1, n_features + 1),
            "normalized_variance": variance[selected],
            "detected_cells": detected,
            "detected_fraction": detected / int(observed.sum()),
            "total_raw_counts": total_counts,
        }
    )
    raw_zero_fraction = 1.0 - float(detected.sum()) / (int(observed.sum()) * n_features)
    return dense, selected, feature_qc, raw_zero_fraction


def write_npz(
    path: Path,
    x: np.ndarray,
    samples: np.ndarray,
    feature_ids: np.ndarray,
    feature_names: np.ndarray,
    feature_labels: np.ndarray,
):
    atomic_savez(
        path,
        {
            "X": x,
            "samples": samples,
            "feature_ids": feature_ids,
            "feature_names": feature_names,
            "features": feature_labels,
        },
    )


def atomic_to_csv(frame: pd.DataFrame, path: Path, **kwargs) -> None:
    """Write a compressed table beside its destination and atomically publish it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    tmp_path = Path(tmp_name)
    try:
        frame.to_csv(tmp_path, compression="gzip", **kwargs)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_raw_manifest(raw_dir: Path):
    manifest = raw_dir / "MANIFEST.sha256"
    return manifest.read_text().strip() if manifest.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("benchmarks/real_pbmc_multiome/data/raw"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("benchmarks/real_pbmc_multiome/data/processed")
    )
    parser.add_argument("--n-features", type=int, default=2000)
    parser.add_argument("--rna-target-sum", type=float, default=10_000.0)
    parser.add_argument(
        "--report-only", action="store_true", help="print raw dimensions and structural missingness"
    )
    args = parser.parse_args()

    if args.n_features < 1:
        parser.error("--n-features must be positive")
    if not np.isfinite(args.rna_target_sum) or args.rna_target_sum <= 0:
        parser.error("--rna-target-sum must be finite and positive")
    if not args.raw_dir.exists():
        raise SystemExit(f"raw directory not found: {args.raw_dir}; run 00_download first")

    counts, features, barcodes, paths = read_mex(args.raw_dir)
    type_counts = features["feature_type"].value_counts().to_dict()
    print(f"cells/barcodes : {counts.shape[0]}")
    print(f"all features   : {counts.shape[1]}")
    for feature_type, number in type_counts.items():
        print(f"  {feature_type:<18}: {number}")
    missing_types = [feature_type for feature_type in EXPECTED_TYPES if feature_type not in type_counts]
    if missing_types:
        raise SystemExit(f"required feature types absent: {missing_types}; found {sorted(type_counts)}")

    modality_specs = {
        "rna": ("Gene Expression", normalize_rna),
        "atac": ("Peaks", normalize_atac),
    }
    prepared = {}
    sample_qc = pd.DataFrame({"sample": barcodes})

    for view, (feature_type, normalizer) in modality_specs.items():
        idx = np.flatnonzero(features["feature_type"].to_numpy() == feature_type)
        raw = counts[:, idx].tocsr()
        totals = np.asarray(raw.sum(axis=1)).ravel()
        detected_per_cell = np.asarray((raw > 0).sum(axis=1)).ravel()
        structural_missing = totals == 0
        sample_qc[f"{view}_total_counts"] = totals
        sample_qc[f"{view}_detected_features"] = detected_per_cell
        sample_qc[f"{view}_structurally_missing"] = structural_missing
        print(
            f"{view:>4}: raw D={raw.shape[1]}, zero-library cells="
            f"{int(structural_missing.sum())}/{raw.shape[0]} "
            f"({structural_missing.mean():.4%})"
        )
        prepared[view] = (idx, raw, structural_missing, normalizer)

    if args.report_only:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_views = {}
    feature_qc_frames = []
    for view, (idx, raw, structural_missing, normalizer) in prepared.items():
        normalized = normalizer(raw, args.rna_target_sum) if view == "rna" else normalizer(raw)
        feature_ids = features.iloc[idx]["feature_id"].to_numpy(dtype=str)
        feature_names = features.iloc[idx]["feature_name"].to_numpy(dtype=str)
        x, selected, feature_qc, raw_zero_fraction = select_and_scale(
            normalized,
            raw,
            feature_ids,
            feature_names,
            args.n_features,
            structural_missing,
        )
        labels = unique_labels(feature_ids[selected], feature_names[selected])
        out_path = args.out_dir / f"view_{view}.npz"
        write_npz(
            out_path,
            x,
            barcodes,
            feature_ids[selected],
            feature_names[selected],
            labels,
        )
        feature_qc.insert(0, "view", view)
        feature_qc_frames.append(feature_qc)
        nonfinite = int((~np.isfinite(x)).sum())
        manifest_views[view] = {
            "file": out_path.name,
            "file_sha256": sha256_file(out_path),
            "shape": [int(x.shape[0]), int(x.shape[1])],
            "raw_feature_type": modality_specs[view][0],
            "raw_features": int(raw.shape[1]),
            "selected_features": int(x.shape[1]),
            "zero_library_cells": int(structural_missing.sum()),
            "structural_missing_cell_fraction": float(structural_missing.mean()),
            "processed_nonfinite_entries": nonfinite,
            "processed_nonfinite_fraction": float(nonfinite / x.size),
            "raw_zero_fraction_selected_features_observed_cells": raw_zero_fraction,
            "normalization": (
                f"library-size normalize to {args.rna_target_sum:g}, log1p"
                if view == "rna"
                else "TF-IDF: tf * log(1 + N/(1 + detected_cells))"
            ),
            "feature_selection": "top variance after modality-specific normalization",
            "scaling": "z-score over modality-observed cells (sample sd, ddof=1)",
            "sample_order_sha256": sha256_strings(barcodes),
            "feature_ids_sha256": sha256_strings(feature_ids[selected]),
            "feature_labels_sha256": sha256_strings(labels),
        }
        print(
            f"wrote {out_path} {x.shape}; selected raw-zero fraction={raw_zero_fraction:.4%}; "
            f"processed non-finite={nonfinite}"
        )

    atomic_to_csv(
        sample_qc,
        args.out_dir / "sample_qc.tsv.gz",
        sep="\t",
        index=False,
    )
    atomic_to_csv(
        pd.concat(feature_qc_frames, ignore_index=True),
        args.out_dir / "feature_qc_selected.tsv.gz",
        sep="\t",
        index=False,
    )

    manifest = {
        "dataset": DATASET_NAME,
        "dataset_page": DATASET_PAGE,
        "paired_modalities": True,
        "n_cells": int(counts.shape[0]),
        "n_raw_features_total": int(counts.shape[1]),
        "raw_features_by_type": {key: int(value) for key, value in type_counts.items()},
        "n_features_requested_per_view": int(args.n_features),
        "views": manifest_views,
        "raw_files": paths,
        "raw_sha256": read_raw_manifest(args.raw_dir),
        "zero_semantics": "sparse zeros are observed counts/cut-site counts, not missing values",
        "imputation": "none during preprocessing",
        "structural_missingness_policy": "zero-library modality rows are stored as NaN",
        "prepared_at": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    atomic_write_text(args.out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {args.out_dir / 'manifest.json'}")
    print("next: python benchmarks/real_pbmc_multiome/02_check_missingness.py")


if __name__ == "__main__":
    main()
