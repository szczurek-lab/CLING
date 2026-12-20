#!/usr/bin/env python3
"""Shared annotation, score and display helpers for GBM figures."""

from __future__ import annotations
import os
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_annotations(proc_dir: str | Path, samples: list[str]) -> pd.DataFrame:
    """Align the annotations and fold G-CIMP expression subtypes into Proneural."""
    proc_dir = Path(proc_dir)
    cov = pd.read_csv(proc_dir / "covariates.tsv", sep="\t", index_col=0, dtype=str)
    lab_path = proc_dir / "labels.tsv"
    if lab_path.exists():
        lab = pd.read_csv(lab_path, sep="\t", index_col=0, dtype=str)
        ann = cov.reindex(samples).join(lab.reindex(samples), rsuffix="_lab")
    else:
        ann = cov.reindex(samples)
    if "transcriptional_subtype" in ann.columns:
        ann["transcriptional_subtype"] = ann["transcriptional_subtype"].replace(
            {"G-CIMP": "Proneural", "G_CIMP": "Proneural"})
    return ann


# --------------------------------------------------------------------------- #
# covariate resolution
# --------------------------------------------------------------------------- #
# For each covariate, an ordered list of case-insensitive regex
# patterns to try against the real column headers. First hit wins. The tidy
# label names (from labels.tsv) are listed first so they always take priority
# over any raw clinical column with a similar name.
_COVARIATE_PATTERNS: dict[str, list[str]] = {
    # ---- categorical (panel a) ----
    "transcriptional_subtype": [r"^transcriptional_subtype$", r"^expression_subtype$",
                                r"subtype"],
    "gcimp":                   [r"^gcimp$", r"g.?cimp", r"cimp"],
    "methylation_status":      [r"^methylation_status$", r"methylation.*status",
                                r"^methylation$"],
    "mgmt":                    [r"^mgmt$", r"mgmt.*status", r"mgmt"],
    "sex":                     [r"^sex$", r"gender"],
    "disease_free_status":     [r"^dfs_status$", r"disease.?free.*status",
                                r"^dfs$", r"dfs.*status"],
    "idh1":                    [r"^idh1$", r"idh1.*mut", r"idh"],
    "tss":                     [r"^tss$", r"tissue.?source.?site",
                                r"source.?site"],
    # ---- numeric (panel b) ----
    "age":                     [r"age.*diagnos", r"^age$", r"diagnosis_age",
                                r"^age_at"],
    "fraction_genome_altered": [r"fraction.*genome.*alter", r"^fga$", r"frac.*genome"],
    "tmb_nonsynonymous":       [r"tmb.*nonsyn", r"nonsyn.*tmb", r"^tmb$",
                                r"tumou?r.*mutation.*burden", r"mutation_count"],
}

# Display names, kept out of the resolver.
PRETTY = {
    "transcriptional_subtype": "Gene Expression Subtype",
    "gcimp": "G-CIMP Methylation",
    "methylation_status": "Methylation Status",
    "mgmt": "MGMT Status",
    "sex": "Sex",
    "disease_free_status": "Disease Free Status",
    "idh1": "IDH1",
    "tss": "TSS",
    "age": "Diagnosis Age",
    "fraction_genome_altered": "Fraction Genome Altered",
    "tmb_nonsynonymous": "TMB (nonsynonymous)",
}

# SOFA uses a G-CIMP guide during fitting.
SEMISUPERVISED = {"sofa"}

METHOD_DISPLAY = {
    "cling": "CLING",
    "mofa": "MOFA",          # never "MOFA+" (repo convention)
    "muvi": "MuVI",
    "pca": "PCA",
    "sofa": "SOFA$^{\\dagger}$",
}


def is_semisupervised(method: str) -> bool:
    return method.strip().lower() in SEMISUPERVISED


def method_label(method: str, latex: bool = False) -> str:
    """Display name for a method. In plain mode the dagger becomes a trailing
    ' (semi-sup.)' note instead of a LaTeX dagger."""
    disp = METHOD_DISPLAY.get(method.strip().lower(), method)
    if not latex:
        disp = disp.replace("$^{\\dagger}$", " (semi-sup.)")
    return disp

# The two covariate kinds, in figure row order.
FIGURE_CATEGORICAL = ["disease_free_status", "transcriptional_subtype", "gcimp",
                   "methylation_status", "mgmt", "sex"]
FIGURE_NUMERIC = ["age", "fraction_genome_altered", "tmb_nonsynonymous"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def resolve_covariate(key: str, columns: list[str]) -> str | None:
    """Return the real header in `columns` that best matches requested `key`,
    or None. Tries, in order: exact tidy-name match, then each regex pattern
    against the normalised headers.
    """
    norm_map = {c: _norm(c) for c in columns}
    # exact normalised match first
    for c, nc in norm_map.items():
        if nc == _norm(key):
            return c
    for pat in _COVARIATE_PATTERNS.get(key, []):
        rx = re.compile(pat, re.IGNORECASE)
        for c in columns:
            if rx.search(str(c)) or rx.search(norm_map[c]):
                return c
    return None


def resolve_covariates(requested: list[str], ann: pd.DataFrame,
                       verbose: bool = True) -> dict[str, str]:
    """Resolve each requested covariate key -> real column in `ann`. Prints a
    resolution table. Returns only the ones that resolved (missing ones are
    reported but omitted, so the scripts degrade gracefully rather than crash).
    """
    cols = list(ann.columns)
    resolved: dict[str, str] = {}
    rows = []
    for key in requested:
        col = resolve_covariate(key, cols)
        if col is not None:
            n_non_na = int(ann[col].notna().sum())
            resolved[key] = col
            rows.append((key, col, n_non_na, "ok"))
        else:
            rows.append((key, "-", 0, "NOT FOUND"))
    if verbose:
        w = max(len(r[0]) for r in rows) + 1
        print("covariate resolution (requested -> real column in covariates/labels):")
        for key, col, n, status in rows:
            flag = "" if status == "ok" else "   <-- absent; will be skipped"
            print(f"  {key:<{w}} -> {str(col):<34} n={n:<4} {status}{flag}")
    missing = [k for k in requested if k not in resolved]
    if missing:
        print(f"[warn] {len(missing)} requested covariate(s) not found: {missing}")
        print("       Inspect the printed column list; extend _COVARIATE_PATTERNS "
              "in factor_figure_common.py if a name is unusual.")
    return resolved


def dump_columns(ann: pd.DataFrame) -> None:
    """Print every available column (once) so unresolved covariates can be
    matched by eye."""
    cols = list(ann.columns)
    print(f"\nall {len(cols)} available annotation columns:")
    for i in range(0, len(cols), 3):
        print("   " + "".join(f"{c:<34}" for c in cols[i:i + 3]))
    print()


# --------------------------------------------------------------------------- #
# Z / fit loading
# --------------------------------------------------------------------------- #
def load_fit(results_dir: str | Path, method: str, seed: int):
    """Load Z (N x K), sample list, and (if present) per-view feature names and
    W, from <results-dir>/<method>/seed<seed>.npz. Orients Z to (N, K)."""
    npz = Path(results_dir) / method / f"seed{seed}.npz"
    if not npz.exists():
        sys.exit(f"fit not found: {npz}")
    d = np.load(npz, allow_pickle=True)
    if "Z" not in d.files:
        sys.exit(f"no 'Z' array in {npz}; keys = {list(d.files)}")
    Z = np.asarray(d["Z"], dtype=float)
    samples = [str(s) for s in d["samples"]] if "samples" in d.files else None
    # orient to (N, K): N (samples, ~275) >> K (~25)
    if samples is not None and Z.shape[0] != len(samples) and Z.shape[1] == len(samples):
        Z = Z.T
    return Z, samples, d


def discover_seeds(results_dir: str | Path, method: str) -> list[int]:
    mdir = Path(results_dir) / method
    seeds = []
    for p in mdir.glob("seed*.npz"):
        m = re.match(r"seed(\d+)\.npz$", p.name)
        if m:
            seeds.append(int(m.group(1)))
    return sorted(seeds)


# --------------------------------------------------------------------------- #
# BH correction (statsmodels if available, else self-contained)
# --------------------------------------------------------------------------- #
def bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values over a flat array of p-values (NaNs passed
    through). Uses statsmodels if importable, else an equivalent in-house
    implementation so the script runs even where statsmodels is absent."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    try:
        from statsmodels.stats.multitest import multipletests
        q = multipletests(pv, method="fdr_bh")[1]
    except Exception:
        m = pv.size
        order = np.argsort(pv)
        ranked = pv[order] * m / (np.arange(m) + 1)
        # enforce monotonicity from the largest p downwards
        q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
        q_sorted = np.clip(q_sorted, 0, 1)
        q = np.empty(m)
        q[order] = q_sorted
    out[ok] = q
    return out


def neg_log10(q: np.ndarray) -> np.ndarray:
    """-log10(q) with a floor so q=0 doesn't produce inf; NaNs preserved."""
    q = np.asarray(q, dtype=float)
    out = np.full(q.shape, np.nan)
    ok = np.isfinite(q)
    floored = np.clip(q[ok], 1e-300, 1.0)
    out[ok] = -np.log10(floored)
    return out
