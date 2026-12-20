#!/usr/bin/env python3
"""Figure 4, two CLING methylation programs and their cross-method comparison.

Use a seed's association table plus either its fitted scores or the matching
row of methylation_program_contrast.csv. No patient scores are needed when
both --assoc-tsv and --contrast-csv are supplied.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gbm_print import Chart

CLING_RED = "#c0392b"
METHOD_COLOR = {"CLING": CLING_RED, "MOFA": "#4c72b0", "MuVI": "#9467bd",
                "PCA": "#999999", "SOFA": "#2e8b57"}
C_AXIS, C_OTHER = "#15697b", "#f0a202"
PRETTY_LAB = {"methylation_status": "methylation", "gcimp": "G-CIMP", "idh1": "IDH1",
              "transcriptional_subtype": "subtype"}


def correlation(args, assoc, axis, other):
    """Check that the selected pair, fit and associations agree before using r."""
    if args.contrast_csv is not None:
        data = pd.read_csv(args.contrast_csv)
        rows = data[(data.method_key == args.method) & (data.seed == args.seed)]
        if len(rows) != 1:
            raise ValueError(f"Expected one contrast row for {args.method}, seed {args.seed}")
        row = rows.iloc[0]
        if (row.K_eff != len(assoc) or row.axis_factor != axis or row.second_factor != other
                or not np.isfinite(row.orth_r) or abs(row.orth_r) > 1):
            raise ValueError("Selected factors or correlation inconsistent with the contrast table")
        expected = [row.axis_gcimp, row.axis_meth, row.second_meth, row.second_gcimp, row.second_idh1]
        observed = [assoc.at[axis, "gcimp"], assoc.at[axis, "methylation_status"],
                    assoc.at[other, "methylation_status"], assoc.at[other, "gcimp"], assoc.at[other, "idh1"]]
        if not np.allclose(observed, expected, rtol=0, atol=1e-10):
            raise ValueError("Association values inconsistent with the contrast table")
        return row.orth_r

    fit = args.results_dir / args.method / f"seed{args.seed}.npz"
    with np.load(fit) as data:
        scores = np.asarray(data["Z"], dtype=float)
    if scores.shape[1] != len(assoc):
        scores = scores.T
    if scores.shape[1] != len(assoc):
        raise ValueError("Inconsistent number of factors in fit and association table")
    i, j = assoc.index.get_loc(axis), assoc.index.get_loc(other)
    return np.corrcoef(scores[:, i], scores[:, j])[0, 1]


def render(out_dir, labels, axis, other, va, vo, r, summary, threshold):
    chart = Chart(4, 178, 44)
    bottom, top = 25., chart.height - 20.
    mid = (bottom + top) / 2
    methods = summary.method.tolist()
    colors = [METHOD_COLOR.get(m, "#555555") for m in methods]
    cling = summary.loc[summary.method == "CLING", "second_meth_mean"].item()
    titles = [("Two distinct CLING", "methylation patterns"),
              ("2nd-program", "recovery rate"), ("2nd-program", "strength"),
              ("Absolute correlation", "between factors")]
    # Preserve the 5% margin around the full mean ± SD range in panel d.
    sd = summary.abs_r_sd.fillna(0)
    low = min(0., (summary.abs_r_mean - sd).min())
    high = max(threshold, (summary.abs_r_mean + sd).max())
    pad = (high - low) * .05
    limits = [(0., 1.), (0., 1.14), (0., 1.), (low - pad, high + pad)]
    panels = [(23, 126), (158, 253), (281, 376), (408, 503)]
    for j, (left, right) in enumerate(panels):
        ymin, ymax = limits[j]

        def y(value):
            return bottom + (top - bottom) * (value - ymin) / (ymax - ymin)

        chart.label([5, 136, 263, 386][j], chart.height - 8, "abcd"[j], 9, weight="Bold")
        for k, title in enumerate(titles[j]):
            chart.label((left + right) / 2, chart.height - 5 - 8*k, title,
                        7.3, weight="Bold", sx=.93, maxw=93)
        step = .05 if j == 3 else .2
        for tick in np.arange(0, ymax + 1e-9, step):
            chart.line(left - 2, y(tick), left, y(tick))
            chart.label(left - 3.4, y(tick), f"{tick:.2f}" if j == 3 else f"{tick:.1f}",
                        6.2, anchor="r", sx=.885)
        if j == 0:
            chart.label(5.2, mid, "adjusted R²", 6.9, rot=90)
        elif j == 1:
            chart.label(132.5, mid, "fraction of seeds with a", 6.6, rot=90, maxw=top-bottom+2)
            chart.label(140.2, mid, "2nd methylation program", 6.6, rot=90, maxw=top-bottom+2)
        elif j == 2:
            chart.label(262.7, mid, "2nd-program methylation adj. R²", 6.4, rot=90, maxw=top-bottom-2)
        else:
            chart.label(379.8, mid, "|factor–factor r|", 6.6, rot=90)
            chart.label(387.5, mid, "(axis vs 2nd program)", 6.6, rot=90)

        names = [PRETTY_LAB.get(c, c) for c in labels] if j == 0 else methods
        # The bars fill .8 (panel a) or .7 (b–d) of each category pitch.
        pitch = (right - left) / (1.1 * (len(names) - 1 + (.8 if j == 0 else .7)))
        xs = (left + right) / 2 + pitch * (np.arange(len(names)) - (len(names)-1)/2)
        for k, (x, name) in enumerate(zip(xs, names)):
            chart.line(x, bottom, x, bottom - 1.9)
            if j == 0:
                chart.label(x, bottom - 6.3, name, 6.35, sx=.85)
            else:
                chart.label(x, bottom - 6.5, name, 6.25, sx=.84, maxw=17.7)
            if j == 1:
                row = summary.iloc[k]
                chart.label(x, y(row.found_rate) + 4.4, f"{row.n_found}/{row.n_seeds}",
                            6.3, sx=.86, maxw=17.7)

        if j == 0:
            for offset, values, color in [(-.4, va, C_AXIS), (0., vo, C_OTHER)]:
                for x, value in zip(xs + offset*pitch, values):
                    chart.box(x, y(0), .4*pitch, y(value) - y(0), color)
                    chart.label(x + .2*pitch, y(value) + 4.2, f"{value:.2f}", 6.45, sx=.84)
        else:
            field = ["", "found_rate", "second_meth_mean", "abs_r_mean"][j]
            for x, value, color in zip(xs, summary[field], colors):
                if np.isfinite(value) and value != 0:
                    chart.box(x - .35*pitch, y(0), .7*pitch, y(value) - y(0), color)
                elif j >= 2 and not np.isfinite(value):
                    chart.label(x, y(0) + 4.3, "n/a", 6.2)

        if j >= 2:
            sd_field = "second_meth_sd" if j == 2 else "abs_r_sd"
            intervals = [(x, y(m-e), y(m+e)) for x, m, e in zip(xs, summary[field], summary[sd_field])
                         if np.isfinite(m) and np.isfinite(e)]
            for x, a, b in intervals:
                chart.line(x, a, x, b, "#0a0a0a", .67)
            cap = 1.4327  # half-width of each error-bar cap, in points
            for end in (1, 2):
                for interval in intervals:
                    x, level = interval[0], interval[end]
                    chart.line(x-cap, level, x+cap, level, "#0a0a0a", .67)
            if j == 2:
                ref, col, dash, text = cling, CLING_RED, [1.15, 1.35], f"CLING ({cling:.2f})"
            else:
                ref, col, dash, text = threshold, "#4c4c4c", [2.4, 1.65], f"|r| threshold ({threshold:g})"
            chart.line(left, y(ref), right, y(ref), col, .73, dash)
            chart.line(left + 4, 6, left + 16, 6, col, .84, dash)
            chart.label(left + 19, 6, text, 6.25, anchor="l", maxw=77)
        chart.line(left, bottom, left, top, lw=.62)
        chart.line(left, bottom, right, bottom, lw=.62)

    chart.box(6, 3, 5, 6, C_AXIS)
    chart.label(13, 6, f"f{axis.removeprefix('factor_')} G-CIMP/IDH1", 6.2, anchor="l")
    chart.box(61, 3, 5, 6, C_OTHER)
    chart.label(68, 6, f"f{other.removeprefix('factor_')} non-G-CIMP", 6.2, anchor="l")
    chart.label(122.5, 6, f"r = {r:+.3f}", 6.2, anchor="l")
    chart.save(out_dir / "meth_programs")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--summary-csv", type=Path)
    ap.add_argument("--assoc-tsv", type=Path, help="factor-by-covariate association table")
    ap.add_argument("--contrast-csv", type=Path, help="per-seed methylation program contrasts")
    ap.add_argument("--nongcimp-thr", type=float, default=0.10)
    ap.add_argument("--orth-thr", type=float, default=0.10)
    ap.add_argument("--labels", default="methylation_status,gcimp,idh1")
    args = ap.parse_args()

    catalog = args.results_dir / "summary" / "catalog"
    out_dir = args.out_dir or catalog
    out_dir.mkdir(parents=True, exist_ok=True)
    assoc_p = args.assoc_tsv or args.results_dir / args.method / f"seed{args.seed}_assoc.tsv"
    assoc = pd.read_csv(assoc_p, sep="\t", index_col=0)
    labels = args.labels.split(",")
    if not assoc.index.is_unique or not np.isfinite(assoc[labels].to_numpy()).all():
        raise ValueError("Duplicate factors or missing association values")
    axis = assoc["gcimp"].idxmax()
    cand = assoc.drop(index=axis)
    cand = cand[(cand["gcimp"] < args.nongcimp_thr) & (cand["idh1"] < args.nongcimp_thr)]
    if cand.empty:
        raise SystemExit("no non-G-CIMP methylation factor found")
    other = cand["methylation_status"].idxmax()
    va = assoc.loc[axis, labels].astype(float).to_numpy()
    vo = assoc.loc[other, labels].astype(float).to_numpy()
    r = correlation(args, assoc, axis, other)

    summary = pd.read_csv(args.summary_csv or catalog / "methylation_program_contrast_summary.csv")
    if set(summary["method_key"]) != {"cling", "mofa", "muvi", "pca", "sofa"} or len(summary) != 5:
        raise ValueError("Expected a single row for each of the five GBM methods")
    summary["method"] = summary["method"].replace({"MOFA+": "MOFA"})
    if not np.allclose(summary.found_rate, summary.n_found / summary.n_seeds):
        raise ValueError("Inconsistent methylation program recovery counts and rates")
    render(out_dir, labels, axis, other, va, vo, r, summary, args.orth_thr)
    print(f"Rendered meth_programs.pdf / .png; axis={axis}, 2nd={other}, r={r:+.4f}")


if __name__ == "__main__":
    main()
