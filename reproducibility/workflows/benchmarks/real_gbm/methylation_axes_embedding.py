#!/usr/bin/env python3
"""
methylation_axes_embedding.py -- two CLING methylation factors, with points
coloured by methylation class, G-CIMP status and expression subtype.
Panels use identical coordinates and omit cases missing the displayed label.

Axes are auto-detected (robust to factor renumbering):
  x = top gcimp-associated factor                         (the G-CIMP/IDH axis)
  y = highest methylation_status-associated factor among  (the 2nd methylation program)
      other factors (gcimp < thr AND idh1 < thr)

Inputs (under --results-dir/<method>/): seed<seed>.npz ('Z', 'samples');
covariates from --proc-dir (data/processed, via scoring.load_annotations).
Output: results/summary/discover/fig_methylation_axes_<method>_seed<seed>.{pdf,png}

Run (from benchmarks/real_gbm/, env cling):
  python methylation_axes_embedding.py --method cling --seed 6
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import scoring  # noqa: E402

GBM_DIR = _HERE.parent


def discrete_colors(values):
    cats = sorted({str(c) for c in pd.unique(values) if pd.notna(c)})
    # Display G-CIMP first, in blue, as in the methylation box plots.
    if "G-CIMP" in cats:
        cats.remove("G-CIMP")
        cats.insert(0, "G-CIMP")
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    return {c: cmap(i % cmap.N) for i, c in enumerate(cats)}


def scatter_by(ax, x, y, labels, title, xlabel, ylabel):
    cols = discrete_colors(labels)
    s = labels.astype(str)
    for c, col in cols.items():
        m = (s == c).to_numpy() & np.isfinite(x) & np.isfinite(y)
        if m.any():
            ax.scatter(x[m], y[m], s=16, color=col, label=c, alpha=0.8, linewidths=0)
    ax.set_title(title, fontsize=11, weight="bold", pad=5)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(fontsize=9.0, markerscale=1.2, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=min(3, len(cols)), columnspacing=0.85, handletextpad=0.3, handlelength=1, frameon=False)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)


def detect_axes(assoc: pd.DataFrame, nongcimp_thr: float = 0.10) -> tuple[int, int]:
    """Return the G-CIMP axis and the strongest eligible second methylation axis."""
    if "gcimp" not in assoc.columns:
        sys.exit("no 'gcimp' column in association matrix")
    f_gcimp = int(np.nanargmax(assoc["gcimp"].to_numpy()))
    cand = assoc.drop(index=assoc.index[f_gcimp])
    mask = (cand["gcimp"] < nongcimp_thr) & (cand["idh1"] < nongcimp_thr)
    cand = cand[mask]
    if cand.empty or cand["methylation_status"].dropna().empty:
        sys.exit("no eligible second methylation factor found (check --nongcimp-thr)")
    f2_name = cand["methylation_status"].idxmax()
    f_2nd = int(assoc.index.get_loc(f2_name))
    return f_gcimp, f_2nd


def make_embedding_figure(Z, ann, fx, fy, method, seed, out_path):
    color_by = [c for c in ["methylation_status", "gcimp", "transcriptional_subtype"]
                if c in ann.columns]
    n = max(1, len(color_by))
    fig, grid = plt.subplots(1, n, figsize=(3.35 * n, 3.95), sharex=True, sharey=True, squeeze=False)
    titles = {"methylation_status": "Methylation class", "gcimp": "G-CIMP status",
              "transcriptional_subtype": "Expression subtype"}
    for i, (ax, lab) in enumerate(zip(grid[0], color_by)):
        scatter_by(ax, Z[:, fx], Z[:, fy], ann[lab], titles[lab],
                   f"Factor {fx + 1} score", f"Factor {fy + 1} score" if i == 0 else None)
    fig.subplots_adjust(left=.065, right=.99, top=.90, bottom=.29, wspace=.12)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_path}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--results-dir", default=str(GBM_DIR / "results"), type=Path)
    ap.add_argument("--proc-dir", default=str(GBM_DIR / "data" / "processed"), type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--nongcimp-thr", type=float, default=0.10)
    ap.add_argument("--out-dir", default=None, type=Path)
    args = ap.parse_args()

    npz = Path(args.results_dir) / args.method / f"seed{args.seed}.npz"
    if not npz.exists():
        sys.exit(f"{npz} not found")
    d = np.load(npz, allow_pickle=False)
    Z = np.asarray(d["Z"], float)
    samples = [str(s) for s in d["samples"]]
    ann = scoring.load_annotations(Path(args.proc_dir), samples)
    assoc = scoring.factor_assoc(Z, ann)

    fx, fy = detect_axes(assoc, args.nongcimp_thr)
    rx = float(assoc["gcimp"].iloc[fx])
    ry = float(assoc["methylation_status"].iloc[fy])
    print(f"{args.method} seed{args.seed}: G-CIMP/IDH axis = factor_{fx + 1} "
          f"(gcimp R2={rx:.2f});  2nd methylation program = factor_{fy + 1} "
          f"(methylation R2={ry:.2f})")

    out = args.out_dir or (Path(args.results_dir) / "summary" / "discover")
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"fig_methylation_axes_{args.method}_seed{args.seed}"
    make_embedding_figure(Z, ann, fx, fy, args.method, args.seed, str(base))
    print(f"wrote -> {base}.pdf / .png")


if __name__ == "__main__":
    main()
