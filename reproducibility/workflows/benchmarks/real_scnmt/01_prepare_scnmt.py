#!/usr/bin/env python3
# Align three mouse gastrulation assays and standardize observed entries per feature.
import argparse, json, os, re, sys, datetime
import numpy as np
import pandas as pd

# Canonical modality order (kept stable so view files sort predictably).
VIEW_ORDER = ["RNA", "motif_met", "motif_acc"]

# metadata column -> covariate name written to covariates.tsv
COVARIATE_MAP = {
    "stage": "stage",              # developmental stage (E6.5 / E7.5)
    "lineage10x_2": "celltype_coarse",  # 5-class germ layer
    "lineage10x": "celltype_fine",      # 20-class fine cell type
    "embryo": "embryo",            # embryo/donor -- batch/nuisance key (scIB batch-mixing; NOT a Table 2 task)
}


# ---------- IO helpers -------------------------------------------------------
def load_long(path):
    """scNMT long table -> DataFrame with sample/feature/value/view.

    Tab-separated in the MEFISTO distribution; fall back to comma if needed.
    """
    need = {"sample", "feature", "value", "view"}
    last_err = None
    for sep in ("\t", ","):
        try:
            df = pd.read_csv(path, sep=sep)
        except Exception as e:                       # noqa: BLE001
            last_err = e
            continue
        if need <= set(df.columns):
            return df[["sample", "feature", "value", "view"]].copy()
    sys.exit(f"{os.path.basename(path)} missing expected columns {sorted(need)}; "
             f"last parse error: {last_err}")


def load_metadata(path):
    """scNMT per-cell metadata (tab-separated) indexed by `sample`."""
    for sep in ("\t", ","):
        try:
            m = pd.read_csv(path, sep=sep)
        except Exception:                            # noqa: BLE001
            continue
        if "sample" in m.columns:
            return m.set_index("sample")
    sys.exit(f"{os.path.basename(path)} has no 'sample' column.")


def _slug(name):
    """View name -> file-safe lowercase token (motif_met -> motif_met, RNA -> rna)."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def read_sha(raw_dir):
    cand = os.path.join(raw_dir, "MANIFEST.sha256")
    return open(cand).read().strip() if os.path.exists(cand) else None


# ---------- core -------------------------------------------------------------
def pivot_view(long_df, view):
    """Long rows for one modality -> (cell x feature) wide matrix (NaN = unobserved)."""
    sub = long_df[long_df["view"] == view]
    # a cell/feature pair should be unique; mean is a harmless collapse if not
    return sub.pivot_table(index="sample", columns="feature", values="value", aggfunc="mean")


def build_view(wide, samples, n_features):
    """(cell x feature) wide -> cells x (<=n_features) z-scored features; missing LEFT NaN.

    * reindex to the shared cell order (unobserved cells become all-NaN rows);
    * drop any feature with 0 observed cells (all-NaN column): CLING's dataset
      validation rejects all-NaN columns, and z-scoring them is undefined. (Under
      the previous zero-fill these survived as constant-0 columns; with native
      missing they must go.)
    * if the view has more than n_features features, keep the top-n_features by
      variance over observed values (RNA 887 -> 500; met/acc already 500 -> kept);
    * per-feature z-score using mean/std over OBSERVED cells (nan-aware);
    * residual missing entries are LEFT as NaN. CLING and MOFA handle NaN natively
      (Appendix C.2). Completion for other methods happens at fitting time.
    """
    wide = wide.reindex(samples)                                   # fixed cell order
    obs_any = wide.notna().any(axis=0)                             # drop 0-observed features
    if not bool(obs_any.all()):
        wide = wide.loc[:, obs_any]
    if wide.shape[1] > n_features:
        keep = (wide.var(axis=0, skipna=True)
                .sort_values(ascending=False).head(n_features).index)
        wide = wide[keep]
    mu = wide.mean(axis=0, skipna=True)
    sd = wide.std(axis=0, skipna=True).replace(0, 1).fillna(1)     # guard constant
    z = (wide - mu) / sd                                           # missing stays NaN
    return z


def main():
    ap = argparse.ArgumentParser(description="Prepare MEFISTO scNMT into three CLING modality views.")
    ap.add_argument("--raw-dir", default="benchmarks/real_scnmt/data/raw")
    ap.add_argument("--out-dir", default="benchmarks/real_scnmt/data/processed")
    ap.add_argument("--data", default=None,
                    help="path to scnmt_data.txt.gz (default: <raw-dir>/scnmt_data.txt.gz)")
    ap.add_argument("--metadata", default=None,
                    help="path to scnmt_sample_metadata.txt (default: <raw-dir>/scnmt_sample_metadata.txt)")
    ap.add_argument("--n-features", type=int, default=500,
                    help="features retained per view (manuscript: 500; only reduces RNA)")
    ap.add_argument("--report-only", action="store_true",
                    help="print the view/feature/cell/covariate census and exit")
    args = ap.parse_args()

    data_path = args.data or os.path.join(args.raw_dir, "scnmt_data.txt.gz")
    meta_path = args.metadata or os.path.join(args.raw_dir, "scnmt_sample_metadata.txt")
    for p, what in ((data_path, "scnmt_data.txt.gz"), (meta_path, "scnmt_sample_metadata.txt")):
        if not os.path.exists(p):
            sys.exit(f"{what} not found at {p}\n  run 00_download_scnmt.sh first.")

    long_df = load_long(data_path)
    meta = load_metadata(meta_path)

    # modality views present, in canonical order (any extra appended, sorted)
    present = list(long_df["view"].unique())
    views = [v for v in VIEW_ORDER if v in present] + sorted(set(present) - set(VIEW_ORDER))

    # per-view feature counts and observed-cell counts (census)
    feat_counts, cell_counts = {}, {}
    for v in views:
        sub = long_df[long_df["view"] == v]
        feat_counts[v] = int(sub["feature"].nunique())
        cell_counts[v] = int(sub["sample"].nunique())

    # canonical cell set: metadata cells that also have RNA (the dense modality),
    # in metadata order. (RNA-QC-passing cells == the 1,518-cell panel.)
    rna_cells = set(long_df[long_df["view"] == "RNA"]["sample"]) if "RNA" in present \
        else set(long_df["sample"])
    samples = [s for s in meta.index if s in rna_cells]

    print(f"views (modalities) : {views}")
    for v in views:
        print(f"  {v:<10} features={feat_counts[v]:>5}  observed_cells={cell_counts[v]:>5}")
    print(f"metadata cells     : {len(meta)}")
    print(f"cells used (RNA & metadata): {len(samples)}")
    for meta_col, cov in COVARIATE_MAP.items():
        if meta_col in meta.columns:
            vc = meta.loc[samples, meta_col].value_counts()
            print(f"  {cov:<16} ({meta_col}): {len(vc)} classes -> "
                  + ", ".join(f"{k} {v}" for k, v in vc.items()))
        else:
            print(f"  [warn] metadata has no column {meta_col!r} (for {cov})")
    if args.report_only:
        return

    if len(samples) < 50:
        sys.exit(f"only {len(samples)} cells shared between RNA and metadata; check inputs.")

    # build + write each modality view
    os.makedirs(args.out_dir, exist_ok=True)
    wides = {v: pivot_view(long_df, v) for v in views}
    per_view_D = {}
    for v in views:
        mat = build_view(wides[v], samples, args.n_features)
        per_view_D[v] = int(mat.shape[1])
        mat.to_csv(os.path.join(args.out_dir, f"view_{_slug(v)}.tsv"), sep="\t")

    # covariates (all three are classification targets in Table 2)
    cov_cols = {}
    for meta_col, cov in COVARIATE_MAP.items():
        if meta_col in meta.columns:
            cov_cols[cov] = meta.loc[samples, meta_col].astype(str).values
    covariates = pd.DataFrame(cov_cols, index=samples)
    covariates.index.name = "sample"
    covariates.to_csv(os.path.join(args.out_dir, "covariates.tsv"), sep="\t")

    manifest = {
        "dataset": "scNMT-seq mouse gastrulation (MEFISTO / Argelaguet 2019)",
        "source": "figshare 13233860 (scnmt_data.txt.gz + scnmt_sample_metadata.txt)",
        "views": {v: f"view_{_slug(v)}.tsv" for v in views},
        "n_views": len(views),
        "n_cells": len(samples),
        "n_features_per_view": args.n_features,
        "features_per_view_kept": per_view_D,
        "observed_cells_per_view": {v: cell_counts[v] for v in views},
        "feature_selection": "top-variance per view (only reduces RNA 887 -> 500)",
        "scaling": "per-feature z-score over observed cells; missing left NaN (native for CLING/MOFA, method-specific completion at fit time)",
        "covariates": {"stage": "developmental stage (classification target)",
                       "celltype_coarse": "5-class germ layer (classification target)",
                       "celltype_fine": "20-class cell type (classification target)"},
        "covariate_source_columns": {v: k for k, v in COVARIATE_MAP.items()},
        "class_counts": {cov: covariates[cov].value_counts().to_dict()
                         for cov in covariates.columns},
        "raw_sha256": read_sha(args.raw_dir),
        "prepared_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("\nwrote:")
    for v in views:
        print("  ", os.path.join(args.out_dir, f"view_{_slug(v)}.tsv"),
              f"({len(samples)} x {per_view_D[v]})")
    for f in ("covariates.tsv", "manifest.json"):
        print("  ", os.path.join(args.out_dir, f))
    print("\ncovariates: " + ", ".join(
        f"{c} ({covariates[c].nunique()} classes)" for c in covariates.columns))


if __name__ == "__main__":
    main()
