#!/usr/bin/env python3
"""Render CLING Hallmark enrichment from gsea_long.csv for a single column.

The heatmap contains every NES. Annotations are restricted to q < --fdr.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from matplotlib import cm
import numpy as np
import pandas as pd

from gbm_print import Chart

GBM_DIR = Path(__file__).resolve().parent
DEFAULT_GSEA = GBM_DIR / "results" / "summary" / "gsea" / "gsea_long.csv"

THEMES = [
    (
        "proliferation",
        ["E2F_TARGETS", "G2M_CHECKPOINT", "MITOTIC_SPINDLE", "MYC_TARGETS_V1", "DNA_REPAIR"],
    ),
    ("interferon", ["INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE"]),
    (
        "mesench. / inflamm.",
        [
            "EPITHELIAL_MESENCHYMAL_TRANSITION",
            "TNFA_SIGNALING_VIA_NFKB",
            "HYPOXIA",
            "INFLAMMATORY_RESPONSE",
        ],
    ),
    (
        "metabolic",
        [
            "OXIDATIVE_PHOSPHORYLATION",
            "FATTY_ACID_METABOLISM",
            "MTORC1_SIGNALING",
            "CHOLESTEROL_HOMEOSTASIS",
        ],
    ),
]
PROGRAM_FACTORS = [16, 3, 13, 8, 5, 6, 20, 27, 12]
PROGRAM_LABEL = {
    16: "prolif",
    3: "IFN\u2212",
    13: "IFN+",
    8: "EMT",
    5: "pro/mes",
    6: "OXPHOS",
    20: "mTORC1",
    27: "hypoxia",
    12: "chol",
}
THEME_COLORS = {
    "proliferation": ("#00694f", "#d9f0e9"),
    "interferon": ("#504692", "#eae9f6"),
    "mesench. / inflamm.": ("#993e00", "#ffebdb"),
    "metabolic": ("#9f135f", "#fce2ef"),
}
NAME_OVERRIDE = {
    "EPITHELIAL_MESENCHYMAL_TRANSITION": "MESENCHYMAL TRANSITION",
    "INTERFERON_ALPHA_RESPONSE": "INTERFERON \u03b1 RESP.",
    "INTERFERON_GAMMA_RESPONSE": "INTERFERON \u03b3 RESP.",
    "OXIDATIVE_PHOSPHORYLATION": "OXIDATIVE PHOSPHORYL.",
    "CHOLESTEROL_HOMEOSTASIS": "CHOLESTEROL HOMEOST.",
    "TNFA_SIGNALING_VIA_NFKB": "TNFA/NF-\u03baB SIGNALING",
}
THEME_DISPLAY = {
    "proliferation": "prolif.",
    "interferon": "IFN",
    "mesench. / inflamm.": "mes.-inf.",
    "metabolic": "metab.",
}


def hallmark_rows():
    rows, bounds, t0 = [], [], 0
    for th, names in THEMES:
        for nm in names:
            rows.append((th, nm, "HALLMARK_" + nm))
        bounds.append((th, t0, t0 + len(names)))
        t0 += len(names)
    return rows, bounds


def cling_long(path):
    df = pd.read_csv(path)
    if "method" in df.columns:
        df = df[df["method"] == "cling"].copy()
    if df.empty:
        sys.exit("no cling rows in gsea_long.csv")
    if "seed" not in df or not df["seed"].eq(6).all():
        raise ValueError("Figure 6 requires Hallmark results for the CLING seed 6 fit")
    for c in ("NES", "fdr_q", "factor_idx"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def label_color(rgb):
    """Choose contrasting black or white type from linearized sRGB luminance."""

    def linear(t):
        return t / 12.92 if t <= 0.04045 else ((t + 0.055) / 1.055) ** 2.4

    luminance = sum(w * linear(t) for w, t in zip((0.2126, 0.7152, 0.0722), rgb))
    return "#ffffff" if luminance < 0.179 else "#000000"


def render(df, factors, fdr, out_dir):
    rows, bounds = hallmark_rows()
    terms = [term for _, _, term in rows]
    selected = df[df["term"].isin(terms) & df["factor_idx"].isin(factors)]
    scores = selected.set_index(["term", "factor_idx"], verify_integrity=True)
    scores = scores.reindex(pd.MultiIndex.from_product([terms, factors]))
    if not np.isfinite(scores[["NES", "fdr_q"]].to_numpy()).all():
        raise ValueError(
            "Missing or non-finite NES or FDR for a requested factor and Hallmark term"
        )

    chart = Chart(6, 86, 60)
    left, right, bottom, top = 109.0, chart.width - 1.6, 39.6, chart.height - 12.0
    cw, ch = (right - left) / len(factors), (top - bottom) / len(terms)
    chart.label(
        chart.width / 2,
        chart.height - 5,
        f"Hallmark NES for CLING factors (labels at q < {fdr:.2g})",
        7.7,
        weight="Bold",
        maxw=chart.width - 6,
    )
    cmap = cm.RdBu_r
    for theme, start, end in bounds:
        color, light = THEME_COLORS[theme]
        chart.box(1, top - end * ch + 0.55, 9.3, (end - start) * ch - 1.1, light)
        chart.label(
            5.5,
            top - (end + start) / 2 * ch,
            THEME_DISPLAY[theme],
            6.35,
            color,
            weight="Bold",
            rot=90,
            maxw=(end - start) * ch - 2,
        )
        for i in range(start, end):
            _, name, term = rows[i]
            y = top - (i + 0.5) * ch
            chart.label(
                left - 3,
                y,
                NAME_OVERRIDE.get(name, name.replace("_", " ")),
                6.55,
                color=color,
                anchor="r",
                sx=0.86,
                maxw=left - 15.5,
            )
            for j, factor in enumerate(factors):
                row = scores.loc[term, factor]
                # Same 8-bit RdBu_r scale as the original heatmap, clipped to ±3.
                rgb = np.array(cmap((row.NES + 3) / 6, bytes=True)[:3]) / 255
                chart.box(left + j * cw - 0.025, y - 0.5 * ch - 0.025, cw + 0.05, ch + 0.05, rgb)
                if row.fdr_q < fdr:
                    chart.label(
                        left + (j + 0.5) * cw,
                        y,
                        f"{row.NES:.1f}".replace("-", "−"),
                        6.65,
                        color=label_color(rgb),
                        sx=0.845,
                        maxw=cw - 1.6,
                    )

    for k in [0] + [end for _, _, end in bounds]:
        chart.line(left, top - k * ch, right, top - k * ch)
    for x in [left, right]:
        chart.line(x, bottom, x, top)
    for i, factor in enumerate(factors):
        x = left + (i + 0.5) * cw
        chart.label(x, bottom - 5, f"f{factor}", 6.55, weight="Bold", sx=0.86)
        chart.label(
            x + 0.8, bottom - 10.1, PROGRAM_LABEL.get(factor, ""), 6.45, anchor="r", rot=40, sx=0.89
        )
    chart.label((left + right) / 2, 4.7, "CLING factor", 7.4, weight="Bold")

    # Preserve the sampling grid of the 153-pixel Matplotlib colorbar at 100 dpi.
    lx, ly, lw, lh = 13, 18, 77, 5.2
    ramp = np.rint(cmap((np.arange(153) + 0.095) / 153)[:, :3] * 255) / 255
    for i, rgb in enumerate(ramp):
        chart.box(lx + lw * i / 153, ly, lw / 153 + 0.025, lh, rgb)
    for j in range(5):
        x = lx + lw * j / 4
        chart.line(x, ly, x, ly - 1.8, lw=0.45)
        chart.label(x, ly - 6.2, f"{(j - 2) * 1.5:.1f}".replace("-", "−"), 6.2)
    chart.label(lx + lw / 2, ly + lh + 5, "NES", 6.9, weight="Bold")
    chart.save(out_dir / "fig_gsea_programs_col")
    print(f"Rendered {len(scores)} NES values, {(scores.fdr_q < fdr).sum()} labels at q < {fdr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsea", default=str(DEFAULT_GSEA), type=Path)
    ap.add_argument("--factors", default=",".join(map(str, PROGRAM_FACTORS)))
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--out-dir", default=None, type=Path)
    args = ap.parse_args()
    if not Path(args.gsea).exists():
        sys.exit(f"{args.gsea} not found")
    df = cling_long(Path(args.gsea))
    factors = [int(x) for x in str(args.factors).split(",") if x.strip()]
    out_dir = args.out_dir or Path(args.gsea).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if not factors or len(factors) != len(set(factors)):
        ap.error("Select at least one factor and list each factor only once")
    render(df, factors, args.fdr, out_dir)


if __name__ == "__main__":
    main()
