#!/usr/bin/env python3
"""
Render Figure 3 using the exported association and factor catalog tables.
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

PRETTY = {
    "methylation_status": "methylation", "transcriptional_subtype": "subtype",
    "gcimp": "G-CIMP", "idh1": "IDH1", "mgmt": "MGMT", "TSS": "TSS",
    "SEX": "sex", "AGE": "age", "OS_MONTHS": "OS",
    "KARNOFSKY_PERFORMANCE_SCORE": "KPS",
}
CAT_COLOR = {"biological": "#2e7d4f", "batch": "#c0552f", "program": "#4a78b0", "residual": "#777777"}


def _spans(cats):
    out, i = [], 0
    while i < len(cats):
        j = i
        while j < len(cats) and cats[j] == cats[i]:
            j += 1
        out.append((cats[i], i, j))
        i = j
    return out


SUP = "\u00b2"


def paper_heatmap(path, values, order, cats, labels):
    """Render the manuscript's 178 × 47 mm vector panel from the association matrix."""
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    fonts = Path(__file__).resolve().parent / "fonts"
    for weight in ("Regular", "Medium", "Bold"):
        pdfmetrics.registerFont(TTFont(weight, str(fonts / f"Roboto-{weight}.ttf")))

    group_ink = {"biological": "#226341", "batch": "#A33E18",
                 "program": "#285EA1", "residual": "#525966"}
    height, width = 47 * mm, 178 * mm
    left, right, top, bottom = 49, width - 34, 14.5, height - 13
    nrows, ncols = values.shape
    dx, dy = (right - left) / ncols, (bottom - top) / nrows
    pdf = canvas.Canvas(str(path), pagesize=(width, height), invariant=1, pageCompression=1)
    pdf.setTitle("CLING factor associations with glioblastoma covariates")
    pdf.setAuthor("CLING")
    pdf.setSubject("Adjusted R-squared for 27 factors and eight covariates in the representative seed 6 fit.")

    def colour(rgb, stroke=False):
        if isinstance(rgb, str):
            rgb = tuple(int(rgb[i:i + 2], 16) for i in (1, 3, 5))
        set_rgb = pdf.setStrokeColorRGB if stroke else pdf.setFillColorRGB
        set_rgb(*(v / 255 for v in rgb))

    def rect(x, y, w, h, fill):
        colour(fill)
        pdf.rect(x, height - y - h, w, h, stroke=0, fill=1)

    def line(x, y, x1, y1, ink, weight):
        colour(ink, stroke=True)
        pdf.setLineWidth(weight)
        pdf.line(x, height - y, x1, height - y1)

    def text(x, y, label, font="Medium", size=7.6, ink="#151D25", align="center", maxw=None):
        if maxw and pdfmetrics.stringWidth(label, font, size) >= maxw:
            raise ValueError(f"{label} would overflow the manuscript layout")
        colour(ink)
        pdf.setFont(font, size)
        draw = {"center": pdf.drawCentredString, "left": pdf.drawString, "right": pdf.drawRightString}
        draw[align](x, height - y - 0.352 * size, label)

    def luminance(rgb):
        s = np.asarray(rgb) / 255
        linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
        return linear @ [0.2126, 0.7152, 0.0722]

    # Use the same byte-quantized YlGnBu map as imshow. Saturate colours only,
    # keeping the unrounded scores for the annotation threshold and labels.
    ceiling = 0.9
    cmap = matplotlib.colormaps["YlGnBu"]
    fills = cmap(values / ceiling, bytes=True)[:, :, :3]
    rect(0, 0, width, height, "#FFFFFF")
    dark, white = (5, 15, 23), (255, 255, 255)
    for i, label in enumerate(labels):
        y = top + (i + 0.5) * dy
        text(left - 4, y, label, "Bold" if i == 0 else "Medium", 7.9,
             group_ink["batch"] if i == 0 else "#151D25", "right", left - 5)
        for j, score in enumerate(values[i]):
            x = left + j * dx
            fill = fills[i, j]
            rect(x, top + i * dy, dx, dy, fill)
            if score >= 0.05:
                lightness = luminance(fill) + 0.05
                ink = dark if lightness / (luminance(dark) + 0.05) >= 1.05 / lightness else white
                text(x + dx / 2, y, f"{score:.2f}", size=6.8, ink=ink, maxw=dx - 1.6)

    for i in range(1, nrows):
        y = top + i * dy
        line(left, y, right, y, "#FFFFFF", 1.2 if i in (1, 6) else 0.34)
    for j in range(1, ncols):
        x = left + j * dx
        line(x, top, x, bottom, "#FFFFFF", 0.33)
    for group, start, end in _spans(cats):
        x1, x2 = left + start * dx, left + end * dx
        if start:
            line(x1, top, x1, bottom, "#536070", 0.60)
        # The single residual factor is the last column. Allow its heading
        # to extend into the whitespace above the colour bar.
        span = x2 - x1
        if group == "residual" and end == ncols and end == start + 1:
            text(x1 + 1, 6.6, group.capitalize(), "Bold", 7.7, group_ink[group],
                 align="left", maxw=width - x1 - 3)
        else:
            text((x1 + x2) / 2, 6.6, group.capitalize(), "Bold", 7.7, group_ink[group], maxw=span - 1)
        line(x1 + 0.4, 12.6, x2 - 0.4, 12.6, group_ink[group], 1.35)
    for j, name in enumerate(order):
        text(left + (j + 0.5) * dx, height - 6, name.split("_")[1], size=7.5)
    text(left - 4, height - 6, "CLING factor", align="right", maxw=left - 4)

    # Preserve the original legend's 170 dpi sampling grid (101.28 pt high,
    # first sample 0.693 pixels below its upper edge) as vector strips.
    sx, sw, span = right + 4, 5.8, bottom - top
    grid = 101.28 * 170 / 72
    scale = cmap(1 - (np.arange(round(grid)) + 0.693) / grid)
    for i, fill in enumerate(np.rint(scale[:, :3] * 255).astype(int)):
        rect(sx, top + span * i / len(scale), sw, span / len(scale) + 0.10, fill)
    for value in (0, 0.2, 0.4, 0.6, 0.8, ceiling):
        y = top + (1 - value / ceiling) * span
        line(sx + sw, y, sx + sw + 1.6, y, "#3A4652", 0.5)
        label = ("≥" if value == ceiling else "") + f"{value:.1f}"
        text(sx + sw + 2.7, y, label, "Regular", 6.6, align="left", maxw=width - sx - sw - 2.7)
    pdf.saveState()
    pdf.translate(width - 3.1, height - (top + span / 2))
    pdf.rotate(90)
    pdf.setFont("Medium", 7.4)
    colour("#151D25")
    pdf.drawCentredString(0, -2.1, "Adjusted R²")
    pdf.restoreState()
    pdf.showPage()
    pdf.save()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--batch-covariates", default="TSS")
    ap.add_argument("--molecular-covariates",
                    default="gcimp,idh1,methylation_status,transcriptional_subtype,mgmt")
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--assoc-tsv", type=Path, help="override results/<method>/seed<seed>_assoc.tsv")
    ap.add_argument("--paper", action="store_true",
                    help="write the fixed-layout Figure 3 PDF for CLING seed 6")
    ap.add_argument("--catalog-csv", default=None, type=Path,
                    help="factor_catalog_<method>_seed<seed>.csv (default: in --out-dir)")
    ap.add_argument("--annot-thr", type=float, default=0.05,
                    help="annotate cells with adjR^2 >= this")
    ap.add_argument("--drop-covariates", default="",
                    help="comma list of covariate columns to omit from the y-axis "
                         "(e.g. OS_MONTHS,KARNOFSKY_PERFORMANCE_SCORE)")
    ap.add_argument("--row-height", type=float, default=0.30,
                    help="inches per covariate row; lower = shorter figure (try 0.24-0.34)")
    ap.add_argument("--width", type=float, default=0.0,
                    help="figure width in inches (0 = auto-wide). Set ~3.4 for a single journal column")
    ap.add_argument("--categories", default="biological,batch,program,residual",
                    help="taxonomy groups to show as columns; e.g. 'biological,batch' to keep only "
                         "the factors that carry covariate signal (program/residual are ~empty here)")
    ap.add_argument("--no-annot", action="store_true",
                    help="hide the numeric cell labels (they do not fit once columns get narrow)")
    args = ap.parse_args()

    mdir = Path(args.results_dir) / args.method
    assoc_p = args.assoc_tsv or mdir / f"seed{args.seed}_assoc.tsv"
    if not assoc_p.exists():
        sys.exit(f"missing {assoc_p} -- supply --assoc-tsv from the GBM export")
    assoc = pd.read_csv(assoc_p, sep="\t", index_col=0)

    out_dir = args.out_dir or (Path(args.results_dir) / "summary" / "catalog")
    cat_csv = args.catalog_csv or (out_dir / f"factor_catalog_{args.method}_seed{args.seed}.csv")
    if not cat_csv.exists():
        sys.exit(f"missing {cat_csv} -- supply --catalog-csv from the GBM export")
    cat = pd.read_csv(cat_csv)                       # already in taxonomy order

    order = cat["factor"].tolist()                   # biological -> batch -> program -> residual
    cats = cat["category"].tolist()                  # category per factor, aligned with order

    keep = {c for c in args.categories.split(",") if c}
    _sel = [(f, c) for f, c in zip(order, cats) if c in keep]
    if not _sel:
        sys.exit(f"no factors in categories {sorted(keep)}")
    order = [f for f, c in _sel]
    cats = [c for f, c in _sel]

    batch_cols = [c for c in args.batch_covariates.split(",") if c in assoc.columns]
    molec_cols = [c for c in args.molecular_covariates.split(",") if c in assoc.columns]
    other_cols = [c for c in assoc.columns if c not in batch_cols + molec_cols]
    drop = {c for c in args.drop_covariates.split(",") if c}
    batch_cols = [c for c in batch_cols if c not in drop]
    molec_cols = [c for c in molec_cols if c not in drop]
    other_cols = [c for c in other_cols if c not in drop]
    cols = batch_cols + molec_cols + other_cols
    rowlbl = [PRETTY.get(c, c) for c in cols]

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"factor_covariate_assoc_horizontal_{args.method}_seed{args.seed}"
    if args.paper:
        expected = ["TSS", "gcimp", "idh1", "methylation_status", "transcriptional_subtype", "mgmt", "SEX", "AGE"]
        factors = {f"factor_{i}" for i in range(1, 28)}
        if (args.method, args.seed) != ("cling", 6) or args.no_annot or args.annot_thr != 0.05:
            ap.error("Figure 3 requires CLING seed 6 and annotations at 0.05")
        if not assoc.index.is_unique or set(assoc.index) != factors or len(order) != 27 or set(order) != factors:
            ap.error("Figure 3 requires the same 27 unique factors in the catalog and association table")
        if cols != expected:
            ap.error(f"Figure 3 requires the following covariates in order: {expected}")
        values = assoc.loc[order, cols].to_numpy(dtype=float).T
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            ap.error("Figure 3 requires finite adjusted R² values in [0, 1]")
        paper_heatmap(base.with_suffix(".pdf"), values, order, cats, [s[:1].upper() + s[1:] for s in rowlbl])
        print(f"wrote {base}.pdf ({values.size} cells, {(values >= 0.05).sum()} annotations)")
        return

    # transpose: rows = covariates, columns = factors
    A = assoc.loc[order, cols].values.T              # (n_cov, K)
    K = len(order)
    ncov = len(cols)
    bands = _spans(cats)

    fig_w = args.width if args.width > 0 else max(0.36 * K + 2.8, 9.0)
    fig_h = max(args.row_height * ncov + 1.35, 2.3)
    col_w = (fig_w - 1.4) / max(K, 1)                # ~inches per column (minus y-labels + colorbar)
    narrow = col_w <= 0.24                            # single-column regime
    show_annot = (not args.no_annot) and not narrow
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(A, aspect="auto", cmap="YlGnBu",
                   vmin=0, vmax=min(0.9, max(0.5, float(np.nanmax(A)))))

    # x-axis = factors; rotate the numbers vertical when columns are narrow
    ax.set_xticks(range(K))
    ax.set_xticklabels([f.split("_")[1] for f in order],
                       fontsize=(6 if narrow else 7),
                       rotation=(90 if narrow else 0), va="top")
    ax.tick_params(axis="x", length=0, pad=(3 if narrow else 13))
    ax.set_xlabel("CLING factor", fontsize=9, labelpad=(2 if narrow else 5))

    # y-axis = covariates; batch label(s) coloured like the original
    ax.set_yticks(range(ncov))
    ax.set_yticklabels(rowlbl, fontsize=(7.5 if narrow else 8.5))
    for t in ax.get_yticklabels()[:len(batch_cols)]:
        t.set_color("#c0552f")
        t.set_fontweight("bold")

    # white separators between batch | molecular | other covariate groups
    for j in (len(batch_cols) - 0.5, len(batch_cols) + len(molec_cols) - 0.5):
        ax.axhline(j, color="white", lw=2)

    # taxonomy bands along the x-axis. wide: labels under the grid (numbers sit below them).
    # narrow: labels above the grid (the vertical numbers take the space below). fixed point
    # offsets keep the spacing constant regardless of row height.
    tr = ax.get_xaxis_transform()
    for c, s, e in bands:
        if s > 0:
            ax.axvline(s - 0.5, color="0.25", lw=1.4)
        xc = (s + e) / 2 - 0.5
        if narrow:
            ax.annotate(c, xy=(xc, -0.5), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7,
                        color=CAT_COLOR[c], fontweight="bold")
        else:
            ax.annotate(c, xy=(xc, 0), xycoords=tr, xytext=(0, -2),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=8.5, color=CAT_COLOR[c], fontweight="bold")

    # cell annotations (adjR^2 >= thr), white on dark cells -- only when columns are wide enough
    if show_annot:
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                v = A[i, j]
                if np.isfinite(v) and v >= args.annot_thr:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.4,
                            color="white" if v > 0.5 else "0.15")

    ax.set_ylim(ncov - 0.5, (-1.3 if narrow else -0.6))   # narrow: headroom above for band labels
    ax.set_title(f"CLING factor x covariate association  (adjusted R{SUP})",
                 fontsize=(9 if narrow else 11.5))
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    cb.set_label(f"adjusted R{SUP}", fontsize=8.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {base}.pdf / .png   ({ncov} covariates x {K} factors)")


if __name__ == "__main__":
    main()
