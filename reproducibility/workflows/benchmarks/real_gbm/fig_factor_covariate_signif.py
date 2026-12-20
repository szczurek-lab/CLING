#!/usr/bin/env python3
"""
Render Figure C.16 in Figure 3 factor order. Use one-way ANOVA for categorical
covariates and Spearman correlation for continuous covariates, with a single
Benjamini-Hochberg adjustment across both panels.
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


def catalog_groups(path: Path):
    """[(category, [1-based factor numbers])] in the catalog's display order."""
    catalog = pd.read_csv(path)
    groups = []
    for factor, category in zip(catalog["factor"], catalog["category"]):
        number = int(str(factor).rsplit("_", 1)[-1])
        if groups and groups[-1][0] == category:
            groups[-1][1].append(number)
        else:
            groups.append((category, [number]))
    return groups
# TSS is the batch/tissue-source-site covariate; it defines the batch group and
# is shown as its own row (highlighted) in the categorical panel.
TSS_KEY = "tss"


def taxonomy_order(K: int, groups):
    """Return (col_factor_indices_0based, group_spans, group_labels) for the
    taxonomy layout, restricted to factors that exist in a K-factor fit. Any
    factor in the fit not named in the catalog is appended as 'residual' so
    nothing is silently dropped."""
    named = [f for _, fs in groups for f in fs]
    order, spans, labels = [], [], []
    pos = 0
    for label, fs in groups:
        present = [f for f in fs if 1 <= f <= K]
        if not present:
            continue
        start = pos
        for f in present:
            order.append(f - 1)  # to 0-based
            pos += 1
        spans.append((start, pos))
        labels.append(label)
    # any fit factor not in the taxonomy -> trailing 'residual (other)'
    extra = [k for k in range(1, K + 1) if k not in named]
    if extra:
        start = pos
        for f in extra:
            order.append(f - 1)
            pos += 1
        spans.append((start, pos))
        labels.append("residual")
    return order, spans, labels


def anova_p(cats: pd.Series, z: np.ndarray) -> float:
    """One-way ANOVA p-value: factor scores z grouped by categorical cats."""
    m = cats.notna().to_numpy() & np.isfinite(z)
    c = cats[m].astype(str).to_numpy()
    zz = z[m]
    groups = [zz[c == lev] for lev in sorted(set(c))]
    groups = [g for g in groups if g.size >= 2]
    if len(groups) < 2:
        return np.nan
    try:
        _, p = stats.f_oneway(*groups)
        return float(p)
    except Exception:
        return np.nan


def spearman_rp(x: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Spearman rho and p-value between numeric covariate x and factor z."""
    m = np.isfinite(x) & np.isfinite(z)
    if m.sum() < 4:
        return np.nan, np.nan
    try:
        rho, p = stats.spearmanr(x[m], z[m])
        return float(rho), float(p)
    except Exception:
        return np.nan, np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--results-dir", default="results", type=Path)
    ap.add_argument("--proc-dir", default="data/processed", type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--significance-csv", type=Path,
                    help="controlled Figure C.16 p-values and Spearman coefficients")
    ap.add_argument("--categorical", default=TSS_KEY + "," + ",".join(C.FIGURE_CATEGORICAL),
                    help="comma list of categorical covariate keys (panel a); "
                         "TSS is included first as the batch row, like the new Fig 3")
    ap.add_argument("--numeric", default=",".join(C.FIGURE_NUMERIC),
                    help="comma list of numeric covariate keys (panel b)")
    ap.add_argument("--q-thr", type=float, default=0.05,
                    help="significance threshold for asterisks")
    ap.add_argument("--row-height", type=float, default=0.34,
                    help="height (inches) of each covariate row; keep small for the "
                         "compact look of the new Fig 3")
    ap.add_argument("--no-taxonomy", action="store_true",
                    help="disable taxonomy column grouping (plot factors 1..K in order)")
    ap.add_argument("--catalog-csv", default=None, type=Path,
                    help="factor_catalog_<method>_seed<seed>.csv from the GBM export "
                         "(default: <results-dir>/summary/catalog/)")
    ap.add_argument("--out-dir", default=None, type=Path)
    args = ap.parse_args()

    cat_keys = [c.strip() for c in args.categorical.split(",") if c.strip()]
    num_keys = [c.strip() for c in args.numeric.split(",") if c.strip()]
    if args.significance_csv:
        data = pd.read_csv(args.significance_csv, float_precision="round_trip")
        supplied = set(data.covariate)
        cat_use = [k for k in cat_keys if k in supplied]
        num_use = [k for k in num_keys if k in supplied]
        K = 27
        if ((args.method, args.seed) != ("cling", 6)
                or set(cat_use + num_use) != supplied
                or len(supplied) != 9 or len(data) != K * len(supplied)):
            ap.error("Expected seed 6 with nine covariates and 27 factors")
        factors = [f"factor_{i + 1}" for i in range(K)]

        def grid(value):
            frame = data.pivot(index="factor", columns="covariate", values=value)
            if set(frame.index) != set(range(1, K + 1)):
                ap.error("Incomplete factor indices")
            frame = frame.sort_index()
            frame.index = factors
            return frame

        probs = grid("p")
        if not ((probs >= 0) & (probs <= 1)).to_numpy().all():
            ap.error("Incomplete or invalid p-values")
        p_cat, p_num = probs[cat_use], probs[num_use]
        rho = grid("spearman")[num_use]
        if not (rho.abs() <= 1).to_numpy().all():
            ap.error("Incomplete or invalid Spearman coefficients")
        sign_num = np.sign(rho)
    else:
        Z, samples, _ = C.load_fit(args.results_dir, args.method, args.seed)
        if samples is None:
            sys.exit(f"{args.method} seed{args.seed}: npz has no 'samples'; cannot align covariates.")
        K = Z.shape[1]
        print(f"loaded {args.method} seed{args.seed}: Z {Z.shape} ({K} factors, {len(samples)} samples)")

        ann = C.load_annotations(args.proc_dir, samples)
        resolved = C.resolve_covariates(cat_keys + num_keys, ann)
        if not resolved:
            C.dump_columns(ann)
            sys.exit("no covariates resolved; see the column list above.")
        cat_use = [k for k in cat_keys if k in resolved]
        num_use = [k for k in num_keys if k in resolved]

        # ---- compute raw p-values (and rho sign for numeric) ----
        # Build as numpy arrays first (avoids pandas chained-assignment, which under
        # Copy-on-Write silently writes to a throwaway copy), then wrap once.
        factors = [f"factor_{k + 1}" for k in range(K)]
        p_cat_arr = np.full((K, len(cat_use)), np.nan)
        p_num_arr = np.full((K, len(num_use)), np.nan)
        sign_num_arr = np.full((K, len(num_use)), np.nan)

        for j, key in enumerate(cat_use):
            col = resolved[key]
            for k in range(K):
                p_cat_arr[k, j] = anova_p(ann[col], Z[:, k])
        for j, key in enumerate(num_use):
            col = resolved[key]
            x = pd.to_numeric(ann[col], errors="coerce").to_numpy()
            for k in range(K):
                rho, p = spearman_rp(x, Z[:, k])
                p_num_arr[k, j] = p
                sign_num_arr[k, j] = np.sign(rho) if np.isfinite(rho) else np.nan

        p_cat = pd.DataFrame(p_cat_arr, index=factors, columns=cat_use)
        p_num = pd.DataFrame(p_num_arr, index=factors, columns=num_use)
        sign_num = pd.DataFrame(sign_num_arr, index=factors, columns=num_use)

    # ---- BH across the WHOLE grid (both panels together), like the original ----
    flat = np.concatenate([p_cat.to_numpy().ravel(order="C"),
                           p_num.to_numpy().ravel(order="C")])
    q_flat = C.bh_qvalues(flat)
    n_cat = p_cat.size
    q_cat = pd.DataFrame(q_flat[:n_cat].reshape(p_cat.shape),
                         index=factors, columns=cat_use)
    q_num = pd.DataFrame(q_flat[n_cat:].reshape(p_num.shape),
                         index=factors, columns=num_use)

    if args.significance_csv:
        expected = grid("q")[cat_use + num_use]
        computed = pd.concat([q_cat, q_num], axis=1)
        if not np.allclose(expected.to_numpy(), computed.to_numpy(), rtol=1e-10, atol=0):
            ap.error("Adjusted p-values disagree with joint Benjamini-Hochberg correction")

    nlq_cat = pd.DataFrame(C.neg_log10(q_cat.to_numpy()),
                           index=factors, columns=cat_use)
    nlq_num_signed = pd.DataFrame(
        C.neg_log10(q_num.to_numpy()) * sign_num.to_numpy(),
        index=factors, columns=num_use)

    out_dir = args.out_dir or (Path(args.results_dir) / "summary" / "factor_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.method}_seed{args.seed}"
    # tidy long CSV of everything behind the figure
    rows = []
    for key in cat_use:
        for k in range(K):
            f = factors[k]
            rows.append({"panel": "categorical", "factor": f,
                         "covariate": C.PRETTY.get(key, key),
                         "p": p_cat.loc[f, key], "q": q_cat.loc[f, key],
                         "neglog10q": nlq_cat.loc[f, key], "sign": np.nan})
    for key in num_use:
        for k in range(K):
            f = factors[k]
            rows.append({"panel": "continuous", "factor": f,
                         "covariate": C.PRETTY.get(key, key),
                         "p": p_num.loc[f, key], "q": q_num.loc[f, key],
                         "neglog10q": nlq_num_signed.loc[f, key],
                         "sign": sign_num.loc[f, key]})
    pd.DataFrame(rows).to_csv(out_dir / f"fig_factor_covariate_signif_{tag}.csv", index=False)

    # ---- figure: two stacked thin-row panels, taxonomy-grouped columns ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    # column order: taxonomy-grouped (default) or plain 1..K
    if args.no_taxonomy:
        col_order = list(range(K))
        group_spans, group_labels = [(0, K)], [""]
    else:
        catalog = args.catalog_csv or (Path(args.results_dir) / "summary" / "catalog"
                                       / f"factor_catalog_{args.method}_seed{args.seed}.csv")
        if not catalog.exists():
            sys.exit(f"missing {catalog} -- provide the exported catalog or pass --no-taxonomy")
        col_order, group_spans, group_labels = taxonomy_order(K, catalog_groups(catalog))
    xticklabels = [str(c + 1) for c in col_order]  # 1-based factor numbers
    ncols = len(col_order)

    have_num = len(num_use) > 0
    n_cat, n_num = len(cat_use), len(num_use)

    # reorder the association matrices to the taxonomy column order
    A_full = nlq_cat.to_numpy().T[:, col_order]          # cat covariates x factors
    B_full = (nlq_num_signed.to_numpy().T[:, col_order]  # num covariates x factors
              if have_num else None)

    # figure height: compact, driven by row count; two panels share column width
    rh = args.row_height
    panel_gap = 0.5
    top_pad, bot_pad = 0.7, 1.1
    fig_h = top_pad + bot_pad + rh * n_cat + (panel_gap + rh * n_num if have_num else 0)
    fig_w = 0.31 * ncols + 3.15
    height_ratios = [n_cat, n_num] if have_num else [n_cat]
    fig, axes = plt.subplots(
        2 if have_num else 1, 1, figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.54},
        squeeze=False)
    axes = [row[0] for row in axes]

    def draw_dividers_and_groups(ax, nrows, put_labels):
        """Vertical dividers between taxonomy blocks; group labels below the axis
        (only on the bottom-most panel)."""
        for (s, e) in group_spans[:-1]:
            ax.axvline(e - 0.5, color="0.15", lw=1.1)
        if put_labels:
            for (s, e), lab in zip(group_spans, group_labels):
                if not lab:
                    continue
                col = {"biological": "#2f7d32", "batch": "#c0392b",
                       "program": "#2c5fa8", "residual": "#777777"}.get(lab, "0.3")
                ax.annotate(lab, xy=((s + e - 1) / 2.0, 0), xycoords=ax.get_xaxis_transform(),
                        xytext=(0, -19), textcoords="offset points",
                        ha="center", va="top", fontsize=10, color=col,
                        fontweight="bold", clip_on=False)

    # panel (a): categorical, sequential magma on -log10 q
    axA = axes[0]
    vmaxA = np.nanmax(A_full) if np.isfinite(A_full).any() else 1.0
    imA = axA.imshow(np.ma.masked_invalid(A_full), aspect="auto", cmap="magma_r",
                     norm=Normalize(vmin=0, vmax=max(vmaxA, 1e-6)))
    axA.set_yticks(range(n_cat))
    axA.set_yticklabels([C.PRETTY.get(k, k) for k in cat_use], fontsize=10)
    # highlight the TSS row label (batch covariate), like the new figure
    for i, k in enumerate(cat_use):
        if k == TSS_KEY:
            axA.get_yticklabels()[i].set_color("#c0392b")
            axA.get_yticklabels()[i].set_fontweight("bold")
    axA.set_xticks(range(ncols))
    axA.set_xticklabels(xticklabels, fontsize=8.7)
    axA.set_title("(a) Categorical covariates (ANOVA)", fontsize=11, loc="left")
    for i in range(n_cat):
        for jj, k0 in enumerate(col_order):
            qv = q_cat.loc[factors[k0], cat_use[i]]
            if np.isfinite(qv) and qv < args.q_thr:
                color = "white" if imA.norm(A_full[i, jj]) > 0.47 else "#10141a"
                axA.text(jj, i, "*", ha="center", va="center", fontsize=10,
                         weight="bold", color=color)
    draw_dividers_and_groups(axA, n_cat, put_labels=not have_num)
    if not have_num:
        axA.set_xlabel("CLING factor", fontsize=9)
    cbA = fig.colorbar(imA, ax=axA, fraction=0.02, pad=0.015)
    cbA.set_label(r"$-\log_{10}(q)$", fontsize=10)

    # panel (b): continuous, diverging on signed -log10 q
    if have_num:
        axB = axes[1]
        lim = np.nanmax(np.abs(B_full)) if np.isfinite(B_full).any() else 1.0
        lim = max(lim, 1e-6)
        imB = axB.imshow(np.ma.masked_invalid(B_full), aspect="auto", cmap="RdBu_r",
                         norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim))
        axB.set_yticks(range(n_num))
        axB.set_yticklabels([C.PRETTY.get(k, k) for k in num_use], fontsize=10)
        axB.set_xticks(range(ncols))
        axB.set_xticklabels(xticklabels, fontsize=8.7)
        axB.set_title("(b) Continuous covariates (Spearman)", fontsize=11, loc="left")
        axB.set_xlabel("CLING factor", fontsize=11, labelpad=19)
        for i in range(n_num):
            for jj, k0 in enumerate(col_order):
                qv = q_num.loc[factors[k0], num_use[i]]
                if np.isfinite(qv) and qv < args.q_thr:
                    color = "white" if abs(B_full[i, jj]) > 0.65 * lim else "#10141a"
                    axB.text(jj, i, "*", ha="center", va="center", fontsize=10,
                             weight="bold", color=color)
        draw_dividers_and_groups(axB, n_num, put_labels=True)
        cbB = fig.colorbar(imB, ax=axB, fraction=0.02, pad=0.015)
        cbB.set_label(r"$\mathrm{sign}(\rho)\times-\log_{10}(q)$", fontsize=10)

    # Match the column positions across the panels even when a colour bar
    # spans only the short numeric panel.
    fig.subplots_adjust(left=.18, right=.90, top=.93, bottom=.16)
    base = out_dir / f"fig_factor_covariate_signif_{tag}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # console summary: significant cells per covariate
    print("\nsignificant associations (q < %.2g) per covariate:" % args.q_thr)
    for key in cat_use:
        nsig = int((q_cat[key] < args.q_thr).sum())
        print(f"  [cat] {C.PRETTY.get(key, key):<26} {nsig:>2}/{K} factors")
    for key in num_use:
        nsig = int((q_num[key] < args.q_thr).sum())
        print(f"  [num] {C.PRETTY.get(key, key):<26} {nsig:>2}/{K} factors")
    print(f"\nwrote -> {base}.pdf / .png")
    print(f"wrote -> {out_dir / ('fig_factor_covariate_signif_' + tag + '.csv')}")


if __name__ == "__main__":
    main()
