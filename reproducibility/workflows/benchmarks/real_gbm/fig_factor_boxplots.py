#!/usr/bin/env python3
"""
fig_factor_boxplots.py -- distribution of factor scores across covariate classes
(Figure 5 and Figure C.17): box plots of each factor's scores across (i) gene
expression subtype classes and (ii) methylation status classes.

The script renders the box plots for a set of factors and prints each one's
association profile.
The two categorical panels show the four expression subtypes and the
six methylation classes. Fit and annotation rows are aligned by sample ID.

For each requested factor it draws one row with two boxplot panels:
  left  = factor scores across Gene Expression Subtype classes
  right = factor scores across Methylation Status classes
and prints unadjusted eta squared for descriptive checks. Figure 3 uses
adjusted R squared, calculated separately.

Reads Z + samples from <results-dir>/<method>/seed<seed>.npz and annotations
from --proc-dir. No re-fit.

Run (HPC, cling env, from benchmarks/real_gbm/):
  python fig_factor_boxplots.py --results-dir results --proc-dir data/processed \
      --method cling --seed 6 --factors 2,15,3,5,10 \
      --out-dir results/summary/factor_figures
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import factor_figure_common as C  # noqa: E402

# the two grouping covariates
GROUP_COVARIATES = ["transcriptional_subtype", "methylation_status"]
# association-profile covariates printed per factor to justify the choice
PROFILE_COVARIATES = ["transcriptional_subtype", "methylation_status", "gcimp"]

# stable ordering for the class axes when the labels are the known GBM classes
SUBTYPE_ORDER = ["Classical", "G-CIMP", "Mesenchymal", "Neural", "Proneural"]
METH_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "G-CIMP"]


def eta_squared(cats: pd.Series, z: np.ndarray) -> float:
    """Classical eta^2 (between-group SS / total SS) of z across categories."""
    m = cats.notna().to_numpy() & np.isfinite(z)
    c = cats[m].astype(str).to_numpy()
    zz = z[m]
    if len(set(c)) < 2 or zz.size < 3:
        return np.nan
    grand = zz.mean()
    ss_tot = float(((zz - grand) ** 2).sum())
    if ss_tot <= 0:
        return np.nan
    ss_bet = 0.0
    for lev in set(c):
        g = zz[c == lev]
        ss_bet += g.size * (g.mean() - grand) ** 2
    return float(ss_bet / ss_tot)


def abs_spearman(x: np.ndarray, z: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(z)
    if m.sum() < 4:
        return np.nan
    rho, _ = stats.spearmanr(x[m], z[m])
    return float(abs(rho)) if np.isfinite(rho) else np.nan


def ordered_classes(values: pd.Series, preferred: list[str]) -> list[str]:
    present = [str(c) for c in values.dropna().unique()]
    ordered = [c for c in preferred if c in present]
    ordered += sorted([c for c in present if c not in preferred])
    return ordered


def box_panel(ax, z: np.ndarray, cats: pd.Series, order: list[str],
              title: str, ylabel: str | None):
    data, labels = [], []
    for lev in order:
        m = (cats.astype(str) == lev).to_numpy() & np.isfinite(z)
        if m.sum() >= 1:
            data.append(z[m])
            labels.append(lev)
    if not data:
        ax.set_visible(False)
        return
    # positions explicit; set tick labels after (avoids the labels=/tick_labels=
    # kwarg rename across matplotlib versions)
    bp = ax.boxplot(data, positions=range(1, len(data) + 1), patch_artist=True,
                    widths=0.6, showfliers=False,
                    medianprops=dict(color="0.1", lw=1.2))
    ax.set_xticks(range(1, len(data) + 1))
    import matplotlib.pyplot as _plt
    cmap = _plt.get_cmap("tab10")
    for i, box in enumerate(bp["boxes"]):
        box.set(facecolor=cmap(i % 10), alpha=0.75, edgecolor="0.3", lw=0.7)
    # jittered points on top to show the spread
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        xj = rng.normal(i + 1, 0.05, size=len(d))
        ax.scatter(xj, d, s=6, color="0.2", alpha=0.35, linewidths=0, zorder=3)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_title(title, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def box_panel_compact(ax, z: np.ndarray, cats: pd.Series, order: list[str]):
    """Draw the original marks and return the labels for final-size typesetting."""
    import matplotlib.pyplot as _plt
    data, labels = [], []
    for lev in order:
        m = (cats.astype(str) == lev).to_numpy() & np.isfinite(z)
        if m.sum() >= 1:
            data.append(z[m])
            labels.append(lev)
    if not data:
        raise ValueError("No complete observations for a compact boxplot panel")
    bp = ax.boxplot(data, positions=range(1, len(data) + 1), patch_artist=True,
                    widths=0.62, showfliers=False,
                    medianprops=dict(color="0.1", lw=1.0))
    ax.set_xticks(range(1, len(data) + 1))
    cmap = _plt.get_cmap("tab10")
    for i, box in enumerate(bp["boxes"]):
        box.set(facecolor=cmap(i % 10), alpha=0.78, edgecolor="0.3", lw=0.6)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        xj = rng.normal(i + 1, 0.055, size=len(d))
        ax.scatter(xj, d, s=3.0, color="0.2", alpha=0.30, linewidths=0, zorder=3)
    ax.tick_params(axis="both", labelsize=6.5, length=2, pad=1,
                   labelleft=False, labelbottom=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return labels


def single_column(base, factor, z, subtypes, sub_order, methylation, meth_order):
    """Render the two panels at 86 mm, keeping the data and labels separate."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    # Use a fixed 86 x 53 mm page. Keep labels and marks in vector format,
    # including on compute nodes without the main-text PDF toolkit.
    with plt.rc_context({"pdf.fonttype": 42, "axes.linewidth": 0.7}):
        fig, axes = plt.subplots(1, 2, figsize=(86 / 25.4, 53 / 25.4), sharey=True)
        labels = [box_panel_compact(axes[0], z, subtypes, sub_order),
                  box_panel_compact(axes[1], z, methylation, meth_order)]
        fig.subplots_adjust(left=.133, right=.987, top=.92, bottom=.26, wspace=.22)
        axes[0].yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
        axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axes[0].set_ylabel(f"Factor {factor} score", fontsize=7.4, labelpad=1.5)
        for i, (ax, names) in enumerate(zip(axes, labels)):
            ax.tick_params(labelbottom=True, labelleft=i == 0, labelsize=6.7, pad=1.7)
            ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor")
            ax.set_title(["(a) Subtype", "(b) Methylation class"][i],
                         fontsize=7.4, loc="left", weight="bold", pad=3)
        for ext in (".pdf", ".png"):
            fig.savefig(base.with_suffix(ext), dpi=300, bbox_inches=None)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--results-dir", default="results", type=Path)
    ap.add_argument("--proc-dir", default="data/processed", type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--factors", default="2,15,3,5,10",
                    help="comma list of 1-based factor indices to render")
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--separate", action="store_true",
                    help="also write one standalone figure per factor")
    ap.add_argument("--single-col", action="store_true",
                    help="also write a compact SINGLE-COLUMN figure per factor "
                         "((a)/(b) panels, short titles, no suptitle) for a "
                         "two-column page")
    args = ap.parse_args()

    Z, samples, _ = C.load_fit(args.results_dir, args.method, args.seed)
    if samples is None:
        sys.exit(f"{args.method} seed{args.seed}: npz has no 'samples'; cannot align covariates.")
    K = Z.shape[1]
    factors = [int(x) for x in str(args.factors).split(",") if x.strip()]
    bad = [f for f in factors if not (1 <= f <= K)]
    if bad:
        sys.exit(f"requested factor(s) {bad} out of range; fit has K={K}.")
    print(f"loaded {args.method} seed{args.seed}: Z {Z.shape} ({K} factors, {len(samples)} samples)")

    ann = C.load_annotations(args.proc_dir, samples)
    resolved = C.resolve_covariates(sorted(set(GROUP_COVARIATES + PROFILE_COVARIATES)), ann)
    missing_groups = [g for g in GROUP_COVARIATES if g not in resolved]
    if missing_groups:
        C.dump_columns(ann)
        sys.exit(f"grouping covariate(s) {missing_groups} not found; cannot draw box plots.")

    sub_col = resolved["transcriptional_subtype"]
    meth_col = resolved["methylation_status"]
    sub_order = ordered_classes(ann[sub_col], SUBTYPE_ORDER)
    meth_order = ordered_classes(ann[meth_col], METH_ORDER)

    # ---- association profile per factor (to justify the pick) ----
    print("\nassociation profile of the requested factors (unadjusted eta squared):")
    print(f"  {'factor':<10}{'subtype eta2':>14}{'meth eta2':>12}{'G-CIMP':>10}")
    prof_rows = []
    for f in factors:
        z = Z[:, f - 1]
        e_sub = eta_squared(ann[sub_col], z)
        e_meth = eta_squared(ann[meth_col], z)
        if "gcimp" in resolved:
            e_gcimp = eta_squared(ann[resolved["gcimp"]], z)
        else:
            e_gcimp = np.nan
        prof_rows.append({"factor": f"factor_{f}", "subtype_eta2": e_sub,
                          "meth_eta2": e_meth, "gcimp_eta2": e_gcimp})
        print(f"  factor_{f:<4}{e_sub:>14.3f}{e_meth:>12.3f}{e_gcimp:>10.3f}")

    out_dir = args.out_dir or (Path(args.results_dir) / "summary" / "factor_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_seed{args.seed}"
    pd.DataFrame(prof_rows).to_csv(out_dir / f"fig_factor_profile_{tag}.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- combined figure: one row (2 panels) per factor ----
    nrow = len(factors)
    fig, axes = plt.subplots(nrow, 2, figsize=(10, 2.85 * nrow), sharey="row", squeeze=False)
    for r, f in enumerate(factors):
        z = Z[:, f - 1]
        box_panel(axes[r][0], z, ann[sub_col], sub_order,
                  f"Factor {f} by expression subtype",
                  f"Factor {f} score")
        box_panel(axes[r][1], z, ann[meth_col], meth_order,
                  f"Factor {f} by methylation class", None)
    fig.tight_layout()
    base = out_dir / f"fig_factor_boxplots_{tag}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote -> {base}.pdf / .png  (rows = factors {factors})")

    # ---- optional standalone figure per factor ----
    if args.separate:
        for f in factors:
            z = Z[:, f - 1]
            figf, axf = plt.subplots(1, 2, figsize=(11, 4.4))
            box_panel(axf[0], z, ann[sub_col], sub_order,
                      "Gene Expression Subtype", f"Factor {f}")
            box_panel(axf[1], z, ann[meth_col], meth_order,
                      "Methylation Status", None)
            figf.suptitle(f"Distribution of CLING latent factor {f} across covariate classes",
                          fontsize=12)
            figf.tight_layout()
            bf = out_dir / f"fig_factor{f}_{tag}"
            for ext in ("pdf", "png"):
                figf.savefig(f"{bf}.{ext}", dpi=200, bbox_inches="tight")
            plt.close(figf)
            print(f"wrote -> {bf}.pdf / .png")

    # ---- compact SINGLE-COLUMN figure per factor (for a two-column page) ----
    if args.single_col:
        for f in factors:
            z = Z[:, f - 1]
            bc = out_dir / f"factor{f}_axis_{tag}"
            single_column(bc, f, z, ann[sub_col], sub_order, ann[meth_col], meth_order)
            print(f"wrote -> {bc}.pdf / .png  (single-column, (a)/(b) panels)")

    print(f"wrote -> {out_dir / ('fig_factor_profile_' + tag + '.csv')}")


if __name__ == "__main__":
    main()
