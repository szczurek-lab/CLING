#!/usr/bin/env python3
# Prepare the five standardized organ views from the MEFISTO Evo-Devo table.
import argparse, json, os, re, sys, datetime
import numpy as np
import pandas as pd

# Canonical organ order (kept stable so view files sort predictably).
ORGAN_ORDER = ["Brain", "Cerebellum", "Heart", "Liver", "Testis"]


# ---------- IO helpers -------------------------------------------------------
def load_long(csv_path):
    """MEFISTO evodevo.csv (long) -> DataFrame with group/view/sample/feature/value/time."""
    df = pd.read_csv(csv_path, sep=",", index_col=0)
    need = {"group", "view", "sample", "feature", "value", "time"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"evodevo.csv missing expected columns {sorted(missing)}; "
                 f"got {list(df.columns)}")
    return df


def _slug(name):
    """Organ name -> file-safe lowercase token (Brain -> brain)."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def read_sha(raw_dir):
    cand = os.path.join(raw_dir, "MANIFEST.sha256")
    return open(cand).read().strip() if os.path.exists(cand) else None


# ---------- core -------------------------------------------------------------
def pivot_view(long_df, organ):
    """Long rows for one organ -> (sample x feature) wide matrix."""
    sub = long_df[long_df["view"] == organ]
    return sub.pivot(index="sample", columns="feature", values="value")


def build_view(wide, samples, n_features, max_missing):
    """(sample x feature) wide -> samples x top-N z-scored features.

    Same recipe as real_gbm.build_view: drop high-missingness features, keep the
    top-N by variance, median-impute residual NaNs, per-feature z-score.
    """
    wide = wide.reindex(samples)                                 # fixed sample order
    wide = wide.loc[:, wide.isna().mean(axis=0) <= max_missing]  # drop sparse features
    keep = wide.var(axis=0, skipna=True).sort_values(ascending=False).head(n_features).index
    wide = wide[keep]
    wide = wide.fillna(wide.median(axis=0))                      # impute residual NaNs
    wide = (wide - wide.mean(axis=0)) / wide.std(axis=0).replace(0, 1)  # per-feature z-score
    return wide


def main():
    ap = argparse.ArgumentParser(description="Prepare MEFISTO evodevo into five CLING organ views.")
    ap.add_argument("--raw-dir", default="benchmarks/real_evo_devo/data/raw")
    ap.add_argument("--out-dir", default="benchmarks/real_evo_devo/data/processed")
    ap.add_argument("--csv", default=None,
                    help="path to evodevo.csv (default: <raw-dir>/evodevo.csv)")
    ap.add_argument("--n-features", type=int, default=500,
                    help="top-variance genes retained per organ view (manuscript: 500)")
    ap.add_argument("--max-missing", type=float, default=0.2)
    ap.add_argument("--report-only", action="store_true",
                    help="print the view/species/sample census and exit")
    args = ap.parse_args()

    csv_path = args.csv or os.path.join(args.raw_dir, "evodevo.csv")
    if not os.path.exists(csv_path):
        sys.exit(f"evodevo.csv not found at {csv_path}\n  run 00_download_evodevo.sh first.")

    long_df = load_long(csv_path)

    # organ views present, in canonical order (any extra appended, sorted)
    present = list(long_df["view"].unique())
    organs = [o for o in ORGAN_ORDER if o in present] + sorted(set(present) - set(ORGAN_ORDER))
    species = sorted(long_df["group"].unique())
    samples_all = list(long_df["sample"].drop_duplicates())

    print(f"organs (views) : {organs}")
    print(f"species (groups): "
          + ", ".join(f"{s} ({long_df[long_df.group == s]['sample'].nunique()})" for s in species))
    print(f"samples         : {len(samples_all)}")
    if args.report_only:
        return

    # per-sample covariates: developmental time (age) + species
    obs = (long_df[["sample", "time", "group"]]
           .drop_duplicates()
           .rename(columns={"group": "species", "time": "age"})
           .set_index("sample"))
    obs["time"] = obs["age"]                                     # alias, matches source column name

    # pivot every organ, intersect to the common sample set, fix one order
    wides = {o: pivot_view(long_df, o) for o in organs}
    common = set(obs.index)
    for w in wides.values():
        common &= set(w.index)
    samples = [s for s in obs.index if s in common]              # covariate (== source) order
    if len(samples) < 10:
        sys.exit(f"only {len(samples)} samples shared across all organ views; check evodevo.csv.")

    os.makedirs(args.out_dir, exist_ok=True)
    per_view_D = {}
    for o in organs:
        v = build_view(wides[o], samples, args.n_features, args.max_missing)
        per_view_D[o] = int(v.shape[1])
        v.to_csv(os.path.join(args.out_dir, f"view_{_slug(o)}.tsv"), sep="\t")

    obs = obs.loc[samples, ["age", "species", "time"]]
    obs.to_csv(os.path.join(args.out_dir, "covariates.tsv"), sep="\t")

    manifest = {
        "dataset": "evodevo (MEFISTO / Cardoso-Moreira 2019)",
        "source": "figshare 13233860 (evodevo.csv)",
        "views": {o: f"view_{_slug(o)}.tsv" for o in organs},
        "n_views": len(organs),
        "n_samples": len(samples),
        "n_features_per_view": args.n_features,
        "features_per_view_kept": per_view_D,
        "max_missing": args.max_missing,
        "feature_selection": "top-variance per view",
        "scaling": "per-feature z-score",
        "covariates": {"age": "developmental time index (regression target)",
                       "species": "5-class (classification target)"},
        "species": {s: int((obs["species"] == s).sum()) for s in species},
        "raw_sha256": read_sha(args.raw_dir),
        "prepared_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("\nwrote:")
    for o in organs:
        print("  ", os.path.join(args.out_dir, f"view_{_slug(o)}.tsv"),
              f"({len(samples)} x {per_view_D[o]})")
    for f in ("covariates.tsv", "manifest.json"):
        print("  ", os.path.join(args.out_dir, f))
    print(f"\ncovariates: age (range {int(obs['age'].min())}-{int(obs['age'].max())}), "
          f"species ({obs['species'].nunique()} classes)")


if __name__ == "__main__":
    main()
