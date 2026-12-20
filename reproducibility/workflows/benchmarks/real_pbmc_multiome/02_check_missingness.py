#!/usr/bin/env python3
"""Audit true missingness separately from count-matrix sparsity.

The processed NPZ files store ``X`` as cells x selected features. This script
reports NaN/Inf entry rates, all-missing cells/features, and raw selected-feature
zero fractions from ``manifest.json``. The official data should be complete;
unexpected non-finite values are a stop condition for the method runner.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from artifact_utils import atomic_write_text

THRESHOLDS = (0.0, 0.01, 0.05, 0.20, 0.50)


def audit_view(path: Path):
    with np.load(path, allow_pickle=False) as obj:
        x = np.asarray(obj["X"], dtype=float)
        samples = obj["samples"].astype(str)
        features = obj["features"].astype(str)
    if x.ndim != 2 or x.shape != (len(samples), len(features)):
        raise SystemExit(f"invalid view archive {path}: X={x.shape}")

    nan = np.isnan(x)
    posinf = np.isposinf(x)
    neginf = np.isneginf(x)
    missing = ~np.isfinite(x)
    by_cell = missing.mean(axis=1)
    by_feature = missing.mean(axis=0)
    summary = {
        "file": path.name,
        "shape": [int(x.shape[0]), int(x.shape[1])],
        "nan_entries": int(nan.sum()),
        "positive_inf_entries": int(posinf.sum()),
        "negative_inf_entries": int(neginf.sum()),
        "nonfinite_entries": int(missing.sum()),
        "nonfinite_fraction": float(missing.mean()),
        "all_missing_cells": int((by_cell == 1).sum()),
        "all_missing_features": int((by_feature == 1).sum()),
        "max_cell_missing_fraction": float(by_cell.max(initial=0.0)),
        "max_feature_missing_fraction": float(by_feature.max(initial=0.0)),
        "cells_above_missing_fraction": {
            str(threshold): int((by_cell > threshold).sum()) for threshold in THRESHOLDS
        },
        "features_above_missing_fraction": {
            str(threshold): int((by_feature > threshold).sum()) for threshold in THRESHOLDS
        },
    }
    rows = pd.DataFrame(
        {
            "view": path.stem.removeprefix("view_"),
            "sample": samples,
            "missing_entries": missing.sum(axis=1),
            "missing_fraction": by_cell,
        }
    )
    return summary, rows


def recommendation(view_reports):
    total_entries = sum(np.prod(report["shape"]) for report in view_reports.values())
    total_missing = sum(report["nonfinite_entries"] for report in view_reports.values())
    total_infinite = sum(
        report["positive_inf_entries"] + report["negative_inf_entries"]
        for report in view_reports.values()
    )
    all_missing_features = sum(report["all_missing_features"] for report in view_reports.values())
    fraction = 0.0 if total_entries == 0 else total_missing / total_entries
    view_fractions = {
        view: report["nonfinite_fraction"] for view, report in view_reports.items()
    }
    any_large_view = any(value >= 0.20 for value in view_fractions.values())

    if total_infinite:
        status = "INVALID_INFINITE_VALUES"
        action = "Do not fit or impute. Fix the preprocessing step that produced infinite values."
    elif all_missing_features:
        status = "INVALID_ALL_MISSING_FEATURES"
        action = "Remove all-missing features before fitting any method."
    elif total_missing == 0:
        status = "COMPLETE_PAIRED_MATRIX"
        action = (
            "Do not impute. Pass the same complete matrices to every method. "
            "Sparse zeros are observations, not missing values."
        )
    else:
        status = "STRUCTURAL_OR_ENTRY_MISSINGNESS_PRESENT"
        action = (
            "Do not fit with the current runner. Investigate preprocessing and confirm that "
            "the missingness is structural. If it is retained, define a separate missing-data "
            "analysis before choosing native masks or fit-time completion. Never impute raw zeros."
        )
    return {
        "status": status,
        "total_nonfinite_entries": int(total_missing),
        "total_entries": int(total_entries),
        "overall_nonfinite_fraction": float(fraction),
        "nonfinite_fraction_by_view": view_fractions,
        "overall_at_or_above_20_percent": bool(fraction >= 0.20),
        "any_view_at_or_above_20_percent": bool(any_large_view),
        "large_missingness_at_20_percent": bool(fraction >= 0.20 or any_large_view),
        "recommended_action": action,
    }


def atomic_to_csv(frame: pd.DataFrame, path: Path, **kwargs) -> None:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proc-dir", type=Path, default=Path("benchmarks/real_pbmc_multiome/data/processed")
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="write the audit but return success when the matrix is not complete",
    )
    args = parser.parse_args()

    paths = sorted(args.proc_dir.glob("view_*.npz"))
    if not paths:
        raise SystemExit(f"no view_*.npz in {args.proc_dir}; run 01_prepare first")

    manifest_path = args.proc_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    reports = {}
    cell_rows = []
    reference_samples = None
    for path in paths:
        report, cells = audit_view(path)
        view = path.stem.removeprefix("view_")
        reports[view] = report
        cell_rows.append(cells)
        samples = tuple(cells["sample"])
        if reference_samples is None:
            reference_samples = samples
        elif samples != reference_samples:
            raise SystemExit(f"sample order in {path} differs from the first view")

    raw_zero_fractions = {
        view: info.get("raw_zero_fraction_selected_features_observed_cells")
        for view, info in manifest.get("views", {}).items()
    }
    result = {
        "interpretation": (
            "nonfinite_fraction is missingness; raw_zero_fraction is count sparsity and must not "
            "be imputed"
        ),
        "views": reports,
        "raw_zero_fraction_selected_features_observed_cells": raw_zero_fractions,
        "recommendation": recommendation(reports),
    }

    out = args.json_out or args.proc_dir / "missingness_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(result, indent=2) + "\n")
    atomic_to_csv(
        pd.concat(cell_rows, ignore_index=True),
        args.proc_dir / "missingness_by_cell.tsv.gz",
        sep="\t",
        index=False,
    )

    for view, report in reports.items():
        zero = raw_zero_fractions.get(view)
        zero_text = "n/a" if zero is None else f"{zero:.2%}"
        print(
            f"{view:>4}: missing={report['nonfinite_fraction']:.4%}, "
            f"all-missing cells={report['all_missing_cells']}, "
            f"all-missing features={report['all_missing_features']}, "
            f"raw zero fraction={zero_text} (zeros are observed)"
        )
    rec = result["recommendation"]
    print(f"status: {rec['status']}")
    print(f"overall true missingness: {rec['overall_nonfinite_fraction']:.4%}")
    print(f"recommendation: {rec['recommended_action']}")
    print(f"wrote {out}")
    if rec["status"] != "COMPLETE_PAIRED_MATRIX" and not args.allow_incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
