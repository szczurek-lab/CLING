#!/usr/bin/env python3
"""Align the pinned Brennan molecular annotations with the prepared GBM cohort."""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from gbm_download import SHA256, verify

# clinical-sample column  ->  tidy label name
LABEL_COLS = {
    "EXPRESSION_SUBTYPE": "transcriptional_subtype",
    "G_CIMP_METHYLATION": "gcimp",
    "IDH1_MUTATION":      "idh1",
    "MGMT_STATUS":        "mgmt",
    "METHYLATION_STATUS": "methylation_status",
}
NA_TOKENS = {"", "na", "n/a", "[not available]", "[unknown]", "[not applicable]",
             "[discrepancy]", "[pending]", "nan", "none", "unknown", "."}


def patient_of(barcode):
    """Return the patient portion of a TCGA aliquot barcode."""
    if not isinstance(barcode, str) or not barcode.startswith("TCGA-"):
        return None
    return "-".join(barcode.split("-")[:3])


def read_cbio_clinical(path):
    """cBioPortal clinical: leading '#' metadata rows, then a header row."""
    n_skip = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                n_skip += 1
            else:
                break
    return pd.read_csv(path, sep="\t", skiprows=n_skip, low_memory=False, dtype=str)


def clean(series):
    """Strip whitespace; map missing-value tokens to NaN."""
    s = series.astype(str).str.strip()
    return s.mask(s.str.lower().isin(NA_TOKENS))


def main():
    ap = argparse.ArgumentParser(description="Build GBM ground-truth labels from gbm_tcga_pub2013.")
    ap.add_argument("--raw-dir", default="benchmarks/real_gbm/data/raw")
    ap.add_argument("--out-dir", default="benchmarks/real_gbm/data/processed")
    ap.add_argument("--covariates", default="benchmarks/real_gbm/data/processed/covariates.tsv")
    args = ap.parse_args()

    if not os.path.exists(args.covariates):
        sys.exit("covariates.tsv not found -- run 01_prepare_gbm.py first (" + args.covariates + ")")

    # prepared cohort: index = SAMPLE_ID as used in the views
    cov = pd.read_csv(args.covariates, sep="\t", index_col=0, dtype=str)
    samples = list(cov.index)
    pat = pd.Series({s: patient_of(s) for s in samples})

    source = "gbm_tcga_pub2013/data_clinical_sample.txt"
    path = Path(args.raw_dir) / source
    if not path.is_file():
        sys.exit("Missing molecular labels. Run analysis/gbm_download.py first.")
    verify(path, SHA256[source])
    clin = read_cbio_clinical(path)
    have = [c for c in LABEL_COLS if c in clin.columns]
    absent = [c for c in LABEL_COLS if c not in clin.columns]
    if absent:
        print("WARNING: expected columns not in gbm_tcga_pub2013:", absent)

    key = "PATIENT_ID" if "PATIENT_ID" in clin.columns else "SAMPLE_ID"
    clin = clin.copy()
    clin["__patient__"] = clin[key].map(patient_of)
    for c in have:
        clin[c] = clean(clin[c])
    clin = (clin.dropna(subset=["__patient__"])
                .drop_duplicates("__patient__", keep="first")
                .set_index("__patient__"))

    # join onto our samples by patient key
    labels = pd.DataFrame(index=samples)
    labels.index.name = "SAMPLE_ID"
    labels["PATIENT_ID"] = pat.values
    for c in have:
        labels[LABEL_COLS[c]] = pat.map(clin[c]).values

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "labels.tsv")
    labels.to_csv(out, sep="\t")

    # coverage report -- how many of the cohort actually have each label
    n = len(samples)
    print("\nwrote " + out + "  (" + str(n) + " samples)")
    print("label coverage (non-missing / " + str(n) + "):")
    for c in have:
        name = LABEL_COLS[c]
        col = labels[name]
        nn = int(col.notna().sum())
        vc = col.dropna().value_counts()
        cats = ", ".join(f"{k}={v}" for k, v in vc.items())
        print("  " + name.ljust(24) + str(nn).rjust(4) + "   {" + cats + "}")
    sub = labels["transcriptional_subtype"] if "transcriptional_subtype" in labels else pd.Series(dtype=str)
    if sub.notna().sum() == 0:
        print("\nNOTE: zero transcriptional-subtype labels matched -- check the barcode join.")


if __name__ == "__main__":
    main()
