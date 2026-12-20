#!/usr/bin/env python3
# =============================================================================
# 01_prepare_gbm.py
# Turn the raw cBioPortal `gbm_tcga` study into two CLING-ready views.
#
#   raw study  ->  two z-scored (sample x feature) matrices
#                  [gene expression] + [DNA methylation]   +   covariate/label table
#
# Settings for the paired GBM panel (see studies/gbm/controlled/README.md).
#   * Affymetrix microarray expression and HM27 methylation.
#   * Methylation beta -> M-value (logit) before variance/z-scoring.
#   * Per view: drop high-missingness genes -> top-N variance genes ->
#     median-impute residual NaNs -> per-feature z-score.
#   * Batch label = TSS, parsed straight from the sample barcode (no grouped
#     model; batch is handled post-hoc in the analysis).
#
# Run in the `cling` conda env, from reproducibility/workflows, after raw data retrieval:
#   python benchmarks/real_gbm/01_prepare_gbm.py --report-only
#   python benchmarks/real_gbm/01_prepare_gbm.py            # default Affymetrix+HM27
# =============================================================================
import argparse, json, os, sys, datetime
import numpy as np
import pandas as pd

EXPR_FILES = {
    "agilent":    "data_mrna_agilent_microarray.txt",
    "affymetrix": "data_mrna_affymetrix_microarray.txt",
    "rna_seq_v2": "data_mrna_seq_v2_rsem.txt",
}
METH_FILES = {
    "hm27":     ["data_methylation_hm27.txt"],
    "hm450":    ["data_methylation_hm450.txt"],
    "combined": ["data_methylation_hm27.txt", "data_methylation_hm450.txt"],  # shared probes, union of samples
}
INTEREST_KEYS = ["SUBTYPE", "MGMT", "SEX", "AGE", "OS_STATUS", "OS_MONTHS",
                 "DFS", "KARNOFSKY", "CIMP", "METHYLATION", "GRADE", "IDH"]


# ---------- IO helpers -------------------------------------------------------
def header_samples(path):
    """TCGA sample columns from a matrix header line (cheap; no full load)."""
    with open(path) as fh:
        cols = fh.readline().rstrip("\n").split("\t")
    return {c for c in cols if c.startswith("TCGA-")}


def load_matrix(path):
    """cBioPortal gene-by-sample matrix -> DataFrame (genes x samples, float)."""
    df = pd.read_csv(path, sep="\t", low_memory=False, na_values=["NA", "NaN", ""])
    sample_cols = [c for c in df.columns if c.startswith("TCGA-")]
    id_col = "Hugo_Symbol" if "Hugo_Symbol" in df.columns else df.columns[0]
    df = df[[id_col] + sample_cols].rename(columns={id_col: "gene"})
    df = df[df["gene"].notna() & (df["gene"].astype(str) != "")]
    df = df.groupby("gene", sort=False).mean(numeric_only=True)   # collapse duplicate genes
    return df


def beta_to_mvalue(df, eps=1e-3):
    b = df.clip(lower=eps, upper=1 - eps)
    return np.log2(b / (1 - b))


def load_methylation(raw_dir, choice):
    """Methylation view as M-values (genes x samples)."""
    mats = [load_matrix(os.path.join(raw_dir, f)) for f in METH_FILES[choice]]
    if len(mats) == 1:
        return beta_to_mvalue(mats[0])
    # combined: restrict to shared genes, union of samples, prefer hm450 on overlap
    genes = mats[0].index
    for m in mats[1:]:
        genes = genes.intersection(m.index)
    mats = [m.loc[genes] for m in mats]
    combined = mats[0]
    for m in mats[1:]:
        combined = m.combine_first(combined)   # later file (hm450) takes precedence
    return beta_to_mvalue(combined)


def _read_cbio_clinical(path):
    """cBioPortal clinical file: leading '#' metadata rows, then a header row."""
    n_skip = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                n_skip += 1
            else:
                break
    return pd.read_csv(path, sep="\t", skiprows=n_skip, low_memory=False)


def load_covariates(raw_dir, samples):
    smp_p = os.path.join(raw_dir, "data_clinical_sample.txt")
    pat_p = os.path.join(raw_dir, "data_clinical_patient.txt")
    cov = _read_cbio_clinical(smp_p) if os.path.exists(smp_p) else pd.DataFrame()
    if "SAMPLE_ID" in cov.columns:
        cov = cov.set_index("SAMPLE_ID")
    if os.path.exists(pat_p):
        pat = _read_cbio_clinical(pat_p)
        if "PATIENT_ID" in pat.columns and "PATIENT_ID" in cov.columns:
            cov = (cov.reset_index()
                      .merge(pat, on="PATIENT_ID", how="left")
                      .set_index("SAMPLE_ID"))
    cov = cov.reindex(samples)
    cov["TSS"] = [s.split("-")[1] if isinstance(s, str) and s.startswith("TCGA-")
                  else np.nan for s in cov.index]      # batch label from barcode
    return cov


def scan_covariates(cov):
    cols = list(cov.columns)
    present = sorted({c for c in cols for k in INTEREST_KEYS if k in c.upper()})
    found = {k for c in cols for k in INTEREST_KEYS if k in c.upper()}
    missing = sorted(set(INTEREST_KEYS) - found)
    return present, missing


def read_sha(raw_dir):
    cand = os.path.join(raw_dir, "MANIFEST.sha256")
    return open(cand).read().strip() if os.path.exists(cand) else None


# ---------- core -------------------------------------------------------------
def build_view(df, samples, n_features, max_missing):
    """genes x samples  ->  samples x top-N z-scored features."""
    df = df[samples]
    df = df.loc[df.isna().mean(axis=1) <= max_missing]            # drop sparse genes
    keep = df.var(axis=1, skipna=True).sort_values(ascending=False).head(n_features).index
    df = df.loc[keep].T                                           # samples x features
    df = df.fillna(df.median(axis=0))                             # impute residual NaNs
    df = (df - df.mean(axis=0)) / df.std(axis=0).replace(0, 1)    # per-feature z-score
    return df


def report_intersections(raw_dir):
    expr = {k: (header_samples(os.path.join(raw_dir, f)) if os.path.exists(os.path.join(raw_dir, f)) else set())
            for k, f in EXPR_FILES.items()}
    meth = {}
    for k, fs in METH_FILES.items():
        s, ok = set(), True
        for f in fs:
            p = os.path.join(raw_dir, f)
            if os.path.exists(p):
                s |= header_samples(p)
            else:
                ok = False
        meth[k] = s if ok else set()
    print("expression cohorts :", {k: len(v) for k, v in expr.items()})
    print("methylation cohorts:", {k: len(v) for k, v in meth.items()})
    print("\nboth-views overlap (patients with BOTH views):")
    corner = "expr \\ meth"   # backslash kept out of the f-string (Python 3.11 compat)
    print(f"  {corner:<13}" + "".join(f"{m:>10}" for m in METH_FILES))
    for e in EXPR_FILES:
        print(f"  {e:<13}" + "".join(f"{len(expr[e] & meth[m]):>10}" for m in METH_FILES))
    print("  (default pick = affymetrix x hm27; combined = hm27 u hm450)")


def main():
    ap = argparse.ArgumentParser(description="Prepare TCGA GBM into two CLING views.")
    ap.add_argument("--raw-dir", default="benchmarks/real_gbm/data/raw/gbm_tcga")
    ap.add_argument("--out-dir", default="benchmarks/real_gbm/data/processed")
    ap.add_argument("--expr", choices=list(EXPR_FILES), default="affymetrix")
    ap.add_argument("--meth", choices=list(METH_FILES), default="hm27")
    ap.add_argument("--n-features", type=int, default=5000)
    ap.add_argument("--max-missing", type=float, default=0.2)
    ap.add_argument("--log-expr", action="store_true",
                    help="apply log2(x+1) to expression (use for rna_seq_v2 RSEM, NOT microarray)")
    ap.add_argument("--report-only", action="store_true",
                    help="print candidate cohort intersections and exit")
    args = ap.parse_args()

    if not os.path.isdir(args.raw_dir):
        sys.exit(f"raw dir not found: {args.raw_dir}\n  run analysis/gbm_download.py first.")

    report_intersections(args.raw_dir)
    if args.report_only:
        return

    # --- load chosen views ---
    expr = load_matrix(os.path.join(args.raw_dir, EXPR_FILES[args.expr]))
    if args.log_expr:
        expr = np.log2(expr.clip(lower=0) + 1)
    meth = load_methylation(args.raw_dir, args.meth)

    common = sorted(set(expr.columns) & set(meth.columns))
    print(f"\nchosen pair: expr={args.expr}  meth={args.meth}  ->  {len(common)} samples with both views")
    if len(common) < 50:
        print("  WARNING: very small overlap; reconsider the pair using the table above.")

    cov = load_covariates(args.raw_dir, common)
    expr_v = build_view(expr, common, args.n_features, args.max_missing)
    meth_v = build_view(meth, common, args.n_features, args.max_missing)

    # align all outputs to one sample order
    samples = list(expr_v.index)
    meth_v, cov = meth_v.loc[samples], cov.loc[samples]

    os.makedirs(args.out_dir, exist_ok=True)
    expr_v.to_csv(os.path.join(args.out_dir, "view_expression.tsv"), sep="\t")
    meth_v.to_csv(os.path.join(args.out_dir, "view_methylation.tsv"), sep="\t")
    cov.to_csv(os.path.join(args.out_dir, "covariates.tsv"), sep="\t")

    present, missing = scan_covariates(cov)
    manifest = {
        "study": "gbm_tcga",
        "expr_platform": args.expr, "expr_file": EXPR_FILES[args.expr],
        "meth_platform": args.meth, "meth_files": METH_FILES[args.meth],
        "n_samples": len(samples), "n_features_per_view": args.n_features,
        "max_missing": args.max_missing, "log_expr": args.log_expr,
        "methylation_transform": "beta->M (logit)",
        "feature_selection": "top-variance per view",
        "scaling": "per-feature z-score",
        "batch_label": "TSS (barcode field 2)",
        "covariates_present": present,
        "covariates_missing_of_interest": missing,
        "raw_sha256": read_sha(args.raw_dir),
        "prepared_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("\nwrote:")
    for f in ("view_expression.tsv", "view_methylation.tsv", "covariates.tsv", "manifest.json"):
        print("  ", os.path.join(args.out_dir, f))
    print("\ncovariates found:", present)
    if missing:
        print("of-interest NOT in clinical (likely need Ceccarelli 2016 / TCGAbiolinks):", missing)
    print(f"TSS (batch) levels: {cov['TSS'].nunique()} distinct source sites")


if __name__ == "__main__":
    main()
