#!/usr/bin/env python3
"""
fig_convergence.py -- ELBO convergence trace for the headline CLING GBM fit.

Use --traces-csv for the 250-sweep checkpoints from the controlled run.
The initial ELBO at sweep zero is excluded from the plotted window. The
last marker is the actual final recorded sweep for each displayed seed.
Without a CSV, read legacy dense per-iteration histories from seed*.npz.

Two layouts:
  * default (overlay)  : all seeds on one axis, max-ELBO seed in bold.
  * --facets           : a small-multiples grid, one panel per seed (pass a
                         subset via --seeds to keep the panels readable).

The headline GBM fit carries all K_max = 30 factors to convergence with in-fit
factor dropping DISABLED (a single post-hoc per-view R^2 = 0.01 cut is applied
after the fit, in the runner), so there is no in-fit factor pruning to
visualise.

Examples:

    # overlay, every seed that has a trace
    python benchmarks/real_gbm/fig_convergence.py \
        --results-dir benchmarks/real_gbm/results --seeds all

    # one panel per seed, a readable subset
    python benchmarks/real_gbm/fig_convergence.py \
        --results-dir benchmarks/real_gbm/results \
        --traces-csv benchmarks/real_gbm/results/summary/catalog/convergence.csv \
        --seeds 0,5,11,17,23,24 --facets --ncols 3

Run in the `cling` env from the repo root.
"""
from __future__ import annotations
import argparse
import glob
import math
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))

# canonical model only (factor-specific phi^m_{d,k})
DISPLAY = {"cling": "CLING"}
COLORS = {"cling": "#0072B2"}
_TITLE = "CLING ELBO trajectories"


def _seed_of(path):
    m = re.search(r"seed(\d+)\.npz$", os.path.basename(path))
    return int(m.group(1)) if m else None


def resolve_seeds(results_dir, method, seeds_arg):
    """Return a sorted list of seed ints for `method` from the --seeds arg."""
    if seeds_arg.strip().lower() == "all":
        paths = glob.glob(os.path.join(results_dir, method, "seed*.npz"))
        return sorted(s for s in (_seed_of(p) for p in paths) if s is not None)
    return [int(s) for s in seeds_arg.split(",") if s.strip() != ""]


def load_elbo(results_dir, method, seed):
    """Return the elbo_history array for one fit, or None if absent/empty."""
    path = os.path.join(results_dir, method, f"seed{seed}.npz")
    if not os.path.exists(path):
        print(f"  [skip] {method} seed{seed}: no file {path}")
        return None
    with np.load(path, allow_pickle=False) as d:
        if "elbo_history" not in d.files:
            print(f"  [skip] {method} seed{seed}: npz has no elbo_history "
                  f"(fit predates ELBO capture)")
            return None
        elbo = np.asarray(d["elbo_history"], dtype=float)
    if elbo.size == 0:
        print(f"  [skip] {method} seed{seed}: empty ELBO trace")
        return None
    return elbo


def controlled_traces(path, seeds):
    """Validate a complete series of actual checkpoint indices for each requested seed."""
    table = pd.read_csv(path, float_precision="round_trip")
    want = sorted(table.seed.unique()) if seeds.strip().lower() == "all" else [
        int(s) for s in seeds.split(",") if s.strip()]
    if not want or len(set(want)) != len(want):
        raise ValueError("Select each seed once")
    traces = []
    for seed in want:
        part = table.loc[table.seed == seed].sort_values("sweep")
        sweeps = part.sweep.to_numpy()
        elbo = part.elbo.to_numpy(dtype=float)
        if (len(part) < 2 or not np.isfinite(elbo).all()
                or not np.array_equal(sweeps, np.arange(len(part)) * 250)):
            raise ValueError(f"Missing, duplicate or invalid checkpoint for seed {seed}")
        traces.append(("cling", seed, sweeps[1:], elbo[1:]))
    return traces


def _ylim(pairs, burnin):
    lo, hi = [], []
    for _m, _s, _it, elbo in pairs:
        b = min(burnin, max(0, elbo.size - 1))
        lo.append(float(elbo[b:].min()))
        hi.append(float(elbo[b:].max()))
    if not lo:
        return None
    lo, hi = min(lo), max(hi)
    pad = 0.03 * (hi - lo) if hi > lo else (abs(hi) * 0.01 or 1.0)
    return lo - pad, hi + pad


def draw_overlay(pairs, burnin, out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    by_method = {}
    for m, s, it, elbo in pairs:
        by_method.setdefault(m, []).append((s, it, elbo))
    for m, got in by_method.items():
        c = COLORS.get(m, "#0072B2")
        lbl = DISPLAY.get(m, m)
        best_i = int(np.argmax([e[-1] for _, _, e in got]))
        for i, (s, it, elbo) in enumerate(got):
            if i == best_i:
                lab = lbl if len(got) == 1 else f"{lbl} (max-ELBO seed {s})"
                ax.plot(it, elbo, color=c, lw=1.8, zorder=3, label=lab)
                ax.plot(it[-1], elbo[-1], "o", color=c, ms=4, zorder=4)
            else:
                ax.plot(it, elbo, color=c, lw=0.9, alpha=0.35, zorder=2)
    yl = _ylim(pairs, burnin)
    if yl:
        ax.set_ylim(*yl)
    ax.set_ylabel("ELBO")
    ax.set_xlabel("CAVI sweeps")
    ax.set_title(_TITLE, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    n = len(pairs)
    note = ("representative max-ELBO seed"
            + (f" in bold; {n} seeds overlaid (init_mode=pca, seed-dependent)"
               if n > 1 else ""))
    fig.text(0.012, 0.012, note, fontsize=7.5, color="0.45")
    return fig


def draw_facets(pairs, burnin, ncols, out_dir):
    n = len(pairs)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows),
        sharex=True, sharey=True, squeeze=False)
    flat = axes.ravel()
    yl = _ylim(pairs, burnin)
    for i, (m, s, it, elbo) in enumerate(pairs):
        ax = flat[i]
        c = COLORS.get(m, "#0072B2")
        ax.plot(it, elbo, color=c, lw=1.5)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.plot(it[-1], elbo[-1], "o", color=c, ms=3.5)
        ttl = f"seed {s}" if len(DISPLAY) == 1 else f"{DISPLAY.get(m, m)} seed {s}"
        ax.set_title(ttl.capitalize(), fontsize=10)
        if yl:
            ax.set_ylim(*yl)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
        # label only outer edges: bottom-most panel in each column, left column
        if i + ncols >= n:                     # no panel below -> bottom of column
            ax.set_xlabel("CAVI sweeps", fontsize=9)
        if i % ncols == 0:                     # left column
            ax.set_ylabel("ELBO", fontsize=9)
    for j in range(n, nrows * ncols):          # blank the unused cells
        flat[j].axis("off")
    fig.suptitle(_TITLE, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def main():
    ap = argparse.ArgumentParser(
        description="ELBO convergence trace (headline CLING GBM fit).")
    ap.add_argument("--results-dir", default=os.path.join(_HERE, "results"),
                    help="dir with <method>/seed<seed>.npz (default: results/)")
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default: <results-dir>/summary)")
    ap.add_argument("--traces-csv", help="controlled seed,sweep,elbo checkpoint export")
    ap.add_argument("--methods", default="cling",
                    help="comma-separated registry keys to plot (default: cling)")
    ap.add_argument("--seeds", default="all",
                    help="'all' to glob every seed, or a comma list (default: all)")
    ap.add_argument("--facets", action="store_true",
                    help="one small panel per seed instead of an overlay")
    ap.add_argument("--ncols", type=int, default=3,
                    help="columns in the facet grid (with --facets; default 3)")
    ap.add_argument("--elbo-burnin", type=int, default=0,
                    help="initial plotted checkpoints to omit when scaling the ELBO y-axis")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_dir, "summary")
    os.makedirs(out_dir, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    pairs = []
    if args.traces_csv:
        if methods != ["cling"]:
            ap.error("The controlled ELBO traces are for CLING")
        pairs = controlled_traces(args.traces_csv, args.seeds)
    else:
        for m in methods:
            for s in resolve_seeds(args.results_dir, m, args.seeds):
                elbo = load_elbo(args.results_dir, m, s)
                if elbo is not None:
                    pairs.append((m, s, np.arange(1, elbo.size + 1), elbo))

    if not pairs:
        print(
            "\nNo ELBO trajectories found -- the npz files carry no "
            "elbo_history.\n"
            "Draw from a results grid whose fits captured the ELBO trace; seeds "
            "without a trace are skipped.\n"
            "See this module's docstring for the exact commands."
        )
        return

    if args.facets:
        fig = draw_facets(pairs, args.elbo_burnin, args.ncols, out_dir)
    else:
        fig = draw_overlay(pairs, args.elbo_burnin, out_dir)

    for ext in ("png", "pdf"):
        fp = os.path.join(out_dir, f"fig_convergence.{ext}")
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        print(f"wrote {fp}")
    plt.close(fig)


if __name__ == "__main__":
    main()
