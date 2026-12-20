#!/usr/bin/env python3
"""Factor variance ranking."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRETTY = {
    "methylation_status": "methylation", "transcriptional_subtype": "subtype",
    "gcimp": "G-CIMP", "idh1": "IDH1", "mgmt": "MGMT", "TSS": "TSS",
    "SEX": "sex", "AGE": "age", "OS_MONTHS": "OS", "KARNOFSKY_PERFORMANCE_SCORE": "KPS",
}
CAT_COLOR = {"biological": "#2e7d4f", "batch": "#c0552f", "program": "#4a78b0", "residual": "#777777"}
CAT_TINT = {"biological": "#dcefe0", "batch": "#fadfd2", "program": "#dde8f6", "residual": "#ededed"}
# expression vs methylation shades, kept within each taxonomy hue family is overkill;
# use two neutral view shades and let the taxonomy show via the factor-label colour + a side chip
VIEW_COLOR = {"expression": "#5b8fb0", "methylation": "#b5852a"}
SUP = "\u00b2"


def fallback_taxonomy(assoc, batch_cols, molec_cols, bio_thr, batch_thr):
    """Recompute the biological/batch call from the assoc matrix if no catalog CSV.
    program/residual cannot be split without GSEA, so non-clinical -> 'residual'."""
    out = {}
    for f in assoc.index:
        r = assoc.loc[f]
        tss = float(r[batch_cols].max()) if batch_cols else 0.0
        bio = float(r[molec_cols].max()) if molec_cols else 0.0
        bio_name = r[molec_cols].idxmax() if molec_cols and r[molec_cols].notna().any() else None
        if bio >= bio_thr and bio > tss:
            out[str(f)] = ("biological", f"{PRETTY.get(bio_name, bio_name)} (R{SUP}={bio:.2f})")
        elif tss >= batch_thr and tss >= bio:
            out[str(f)] = ("batch", f"TSS / batch (R{SUP}={tss:.2f})")
        else:
            out[str(f)] = ("residual", "\u2014 (no clinical assoc.)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip())
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--catalog-csv", default=None, type=Path,
                    help="explicit path to factor_catalog_<method>_seed<seed>.csv "
                         "(default: <out-dir>/factor_catalog_<method>_seed<seed>.csv)")
    ap.add_argument("--variance-csv", type=Path,
                    help="controlled Figure C.15 aggregate including both views")
    ap.add_argument("--batch-covariates", default="TSS")
    ap.add_argument("--molecular-covariates",
                    default="gcimp,idh1,methylation_status,transcriptional_subtype,mgmt")
    ap.add_argument("--bio-thr", type=float, default=0.10)
    ap.add_argument("--batch-thr", type=float, default=0.10)
    ap.add_argument("--top", type=int, default=0,
                    help="show only the top-N factors in the figure (0 = all); table always full")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()

    mdir = Path(args.results_dir) / args.method
    npz_p = mdir / f"seed{args.seed}.npz"
    joint_per_view, joint_total = None, np.nan
    if args.variance_csv:
        data = pd.read_csv(args.variance_csv, float_precision="round_trip").sort_values("factor")
        if (args.method != "cling" or args.seed != 6
                or not np.array_equal(data.factor.to_numpy(), np.arange(1, 28))):
            ap.error("Expected the 27 retained factors from CLING seed 6")
        vfac = data[["expression", "methylation"]].to_numpy(dtype=float)
        if not np.allclose(np.round(vfac.sum(axis=1), 5), data.total, atol=1e-8, rtol=0):
            ap.error("Inconsistent per-factor totals in the variance summary")
    else:
        with np.load(npz_p, allow_pickle=False) as d:
            if "var_expl_per_factor_view" in d:
                vfac = d["var_expl_per_factor_view"]
            else:
                vfac = d["r2"][d["kept"]]
            if "var_expl_per_view" in d:
                joint_per_view = d["var_expl_per_view"]
            if "var_expl_total" in d:
                joint_total = float(d["var_expl_total"])
    if vfac.ndim != 2 or vfac.shape[1] != 2 or not np.isfinite(vfac).all():
        ap.error("Expected two finite per-factor variance scores per retained factor")
    K = vfac.shape[0]
    factors = [f"factor_{i+1}" for i in range(K)]
    var_expr = vfac[:, 0]
    var_meth = vfac[:, 1]
    var_total = var_expr + var_meth

    df = pd.DataFrame({
        "factor": factors,
        "var_expr": np.round(var_expr, 5),
        "var_meth": np.round(var_meth, 5),
        "var_total": np.round(var_total, 5),
        "dominant_view": np.where(var_meth > var_expr, "methylation", "expression"),
    })

    # ---- attach taxonomy/identity/Hallmark from the catalog CSV if available ----
    out_dir = args.out_dir or (Path(args.results_dir) / "summary" / "catalog")
    cat_p = args.catalog_csv or (out_dir / f"factor_catalog_{args.method}_seed{args.seed}.csv")
    used_catalog = False
    if cat_p.exists():
        cat = pd.read_csv(cat_p)
        # catalog columns: factor, category, identity / top covariate, dominant view,
        #                  top Hallmark (NES, FDR), max_view_R2
        keep = {"factor": "factor", "category": "category",
                "identity / top covariate": "identity", "top Hallmark (NES, FDR)": "hallmark"}
        have = {k: v for k, v in keep.items() if k in cat.columns}
        cat2 = cat[list(have.keys())].rename(columns=have)
        df = df.merge(cat2, on="factor", how="left", validate="one_to_one")
        if args.variance_csv and df.category.tolist() != data.category.tolist():
            ap.error("Variance and catalog factor groups disagree")
        used_catalog = True
        if "category" not in df.columns or df["category"].isna().any():
            print("[warn] catalog present but some factors unmatched; "
                  "unmatched taxonomy will be blank")
    else:
        assoc_p = mdir / f"seed{args.seed}_assoc.tsv"
        if not assoc_p.exists():
            raise SystemExit(
                f"no catalog CSV ({cat_p}) and no assoc.tsv ({assoc_p}) for fallback taxonomy")
        assoc = pd.read_csv(assoc_p, sep="\t", index_col=0)
        bcol = [c for c in args.batch_covariates.split(",") if c in assoc.columns]
        mcol = [c for c in args.molecular_covariates.split(",") if c in assoc.columns]
        tax = fallback_taxonomy(assoc, bcol, mcol, args.bio_thr, args.batch_thr)
        df["category"] = df["factor"].map(lambda f: tax.get(f, ("residual", ""))[0])
        df["identity"] = df["factor"].map(lambda f: tax.get(f, ("", ""))[1])
        df["hallmark"] = ""
        print(f"[note] no catalog CSV at {cat_p} -- recomputed biological/batch from assoc "
              "(program/residual merged into 'residual'; supply --catalog-csv for the full taxonomy)")

    if "category" not in df.columns:
        df["category"] = "residual"
    df["category"] = df["category"].fillna("residual")
    if "identity" not in df.columns:
        df["identity"] = ""
    if "hallmark" not in df.columns:
        df["hallmark"] = ""

    # ---- rank by total variance explained ----
    df = df.sort_values("var_total", ascending=False, kind="mergesort").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)  # strict 1..K in final sorted order

    # NOTE on the fraction columns: the denominator is the SUM of per-factor variances
    # (an over-complete quantity that exceeds the joint var_expl_total, because factors
    # are not orthogonal in data space). So these are each factor's share *of the
    # per-factor decomposition*, NOT "fraction of the data's variance". Use them only for
    # relative ranking statements ("factor_1 is the largest contributor"); for absolute
    # "% of variance explained" use the joint var_expl_per_view / var_expl_total instead.
    pfsum = df["var_total"].sum()
    df["var_frac_of_factorsum"] = np.round(df["var_total"] / pfsum, 4) if pfsum > 0 else np.nan
    df["cum_frac_of_factorsum"] = np.round(df["var_total"].cumsum() / pfsum, 4) if pfsum > 0 else np.nan

    cols = ["rank", "factor", "category", "var_total", "var_expr", "var_meth",
            "dominant_view", "var_frac_of_factorsum", "cum_frac_of_factorsum",
            "identity", "hallmark"]
    cols = [c for c in cols if c in df.columns]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p = out_dir / f"factor_variance_ranking_{args.method}_seed{args.seed}.csv"
    df[cols].to_csv(csv_p, index=False)

    # ---- console report ----
    print(f"\nfactor variance ranking  ({args.method}, seed {args.seed}, K={K}, "
          f"taxonomy from {'catalog CSV' if used_catalog else 'assoc fallback'})")
    print("=" * 78)
    # the HONEST whole-model numbers first
    if joint_per_view is not None:
        print(f"JOINT variance explained (whole model, the '% of variance' numbers):")
        print(f"  expression {joint_per_view[0]:.3f}   methylation {joint_per_view[1]:.3f}"
              f"   total {joint_total:.3f}")
    print(f"per-factor sum (over-complete, NOT 'fraction of data'): {pfsum:.3f}"
          + (f"   [joint total {joint_total:.3f}]" if not np.isnan(joint_total) else ""))
    top_cat = df.iloc[0]["category"]
    print(f"highest-variance factor: {df.iloc[0]['factor']} "
          f"(var={df.iloc[0]['var_total']:.3f}, {df.iloc[0]['dominant_view']}, "
          f"category={top_cat})"
          + ("   <-- NOTE: top-variance factor is BATCH, not biology" if top_cat == "batch" else ""))
    # variance captured by each taxonomy class (as share of the per-factor sum -- relative)
    by_cat = df.groupby("category")["var_total"].sum().sort_values(ascending=False)
    print("\nshare of per-factor variance by taxonomy class (relative ranking, not % of data):")
    for c, v in by_cat.items():
        print(f"  {c:<11} {v:.3f}  ({v/pfsum:.1%} of per-factor sum, {int((df['category']==c).sum())} factors)")
    print("\nranked factors:")
    show = df[["rank", "factor", "category", "var_total", "var_expr", "var_meth",
               "dominant_view", "cum_frac_of_factorsum"]]
    print(show.to_string(index=False))
    print(f"\nwrote -> {csv_p}")

    # ---- figure: stacked horizontal bars (expr + meth), ordered by total, taxonomy chip ----
    if not args.no_fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        dplot = df if args.top <= 0 else df.head(args.top)
        n = len(dplot)
        y = np.arange(n)[::-1]  # highest variance at top

        fig, ax = plt.subplots(figsize=(8.5, max(0.30 * n + 1.5, 4)))
        ax.barh(y, dplot["var_expr"], color=VIEW_COLOR["expression"], edgecolor="white",
                linewidth=0.5, label="expression")
        ax.barh(y, dplot["var_meth"], left=dplot["var_expr"], color=VIEW_COLOR["methylation"],
                edgecolor="white", linewidth=0.5, label="methylation")

        # factor labels coloured by taxonomy; a small category chip at the far left
        ax.set_yticks(y)
        ax.set_yticklabels([f.replace("factor_", "f") for f in dplot["factor"]], fontsize=9.5)
        for tick, cat in zip(ax.get_yticklabels(), dplot["category"]):
            tick.set_color(CAT_COLOR.get(cat, "#333"))
            tick.set_fontweight("bold")

        # annotate total at bar end
        for yi, vt in zip(y, dplot["var_total"]):
            ax.text(vt + dplot["var_total"].max() * 0.004, yi, f"{vt:.3f}", va="center", ha="left", fontsize=8.5, color="0.2")

        ax.set_xlabel("per-factor variance contribution (expression + methylation)", fontsize=9.5)
        ax.set_ylabel("factor (ranked by total variance)", fontsize=9.5)
        ax.set_title(f"{args.method.upper()} factors ranked by per-factor variance, seed {args.seed}",
                     fontsize=12, weight="bold")
        # legend: views + taxonomy, both anchored outside the plot (clear of bars)
        view_handles = [Patch(facecolor=VIEW_COLOR[v], label=v) for v in ("expression", "methylation")]
        cat_handles = [Patch(facecolor=CAT_COLOR[k], label=k)
                       for k in ["biological", "batch", "program", "residual"]
                       if (df["category"] == k).any()]
        leg1 = ax.legend(handles=view_handles, fontsize=9, frameon=False,
                         loc="upper left", bbox_to_anchor=(1.005, 1.0), title="view")
        ax.add_artist(leg1)
        leg2 = ax.legend(handles=cat_handles, fontsize=9, frameon=False,
                  loc="upper left", bbox_to_anchor=(1.005, 0.78), title="taxonomy\n(label colour)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.margins(y=0.01)
        ax.set_xlim(0, float(dplot["var_total"].max()) * 1.12)  # headroom for value labels
        # Leave room for both legends, including the longer view labels.
        fig.subplots_adjust(left=.095, right=.81, bottom=.08, top=.96)
        base = out_dir / f"factor_variance_ranking_{args.method}_seed{args.seed}"
        for ext in ("pdf", "png"):
            fig.savefig(f"{base}.{ext}", dpi=170, bbox_inches="tight",
                        bbox_extra_artists=(leg1, leg2, ax.title, ax.xaxis.label, ax.yaxis.label))
        plt.close(fig)
        print(f"wrote -> {base}.pdf / .png")


if __name__ == "__main__":
    main()
