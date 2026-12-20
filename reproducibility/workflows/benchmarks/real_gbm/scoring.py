#!/usr/bin/env python3
"""GBM factor associations, label recovery and cross-validated decoding."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy import stats

CLUSTER_LABELS = ["transcriptional_subtype", "methylation_status", "gcimp", "mgmt"]
CAT_COVARS = ["TSS", "transcriptional_subtype", "methylation_status",
              "gcimp", "mgmt", "idh1", "SEX"]
NUM_COVARS = ["AGE", "OS_MONTHS", "KARNOFSKY_PERFORMANCE_SCORE"]
MIN_BATCH_R2 = 0.10


# ---------------- factor-covariate association (adjusted R^2) ----------------
def _adj_r2(z, X):
    n, p1 = X.shape
    p = p1 - 1
    if n - p - 1 <= 0:
        return float("nan")
    beta, *_ = np.linalg.lstsq(X, z, rcond=None)
    ss_res = float(((z - X @ beta) ** 2).sum())
    ss_tot = float(((z - z.mean()) ** 2).sum())
    if ss_tot <= 0:
        return float("nan")
    r2 = 1.0 - ss_res / ss_tot
    return float(min(1.0, max(0.0, 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1))))


def assoc_categorical(cats, z):
    m = cats.notna().to_numpy() & np.isfinite(z)
    c = cats[m].astype(str).to_numpy()
    zz = z[m]
    lev = sorted(set(c))
    if zz.size < len(lev) + 2 or len(lev) < 2:
        return float("nan")
    D = np.column_stack([(c == l).astype(float) for l in lev[1:]])
    return _adj_r2(zz, np.column_stack([np.ones(zz.size), D]))


def assoc_numeric(x, z):
    m = np.isfinite(x) & np.isfinite(z)
    if m.sum() < 4:
        return float("nan")
    xr = stats.rankdata(x[m])
    return _adj_r2(z[m], np.column_stack([np.ones(m.sum()), xr]))


def factor_assoc(Z, cov):
    K = Z.shape[1]
    out = {}
    for c in CAT_COVARS:
        if c in cov.columns:
            out[c] = [assoc_categorical(cov[c], Z[:, k]) for k in range(K)]
    for c in NUM_COVARS:
        if c in cov.columns:
            x = pd.to_numeric(cov[c], errors="coerce").to_numpy()
            out[c] = [assoc_numeric(x, Z[:, k]) for k in range(K)]
    return pd.DataFrame(out, index=[f"factor_{k + 1}" for k in range(K)])


# ---------------- recovery metrics ----------------
def cluster_scores(Z, labels, seed):
    """KMeans-on-Z agreement (ARI/NMI) -- secondary, K-sensitive."""
    m = labels.notna().to_numpy()
    n = int(m.sum())
    if n < 10 or Z.shape[1] == 0:
        return {"ari": float("nan"), "nmi": float("nan"), "n": n, "k": 0}
    y = labels[m].astype(str).to_numpy()
    k = len(set(y))
    if k < 2:
        return {"ari": float("nan"), "nmi": float("nan"), "n": n, "k": k}
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(Z[m])
    return {"ari": float(adjusted_rand_score(y, km)),
            "nmi": float(normalized_mutual_info_score(y, km)), "n": n, "k": k}


def decode_scores(Z, labels, seed):
    """Cross-validated balanced accuracy and macro-F1 with regularised logistic regression."""
    m = labels.notna().to_numpy()
    n = int(m.sum())
    if n < 20 or Z.shape[1] == 0:
        return {"bal_acc": float("nan"), "f1_macro": float("nan"),
                "chance": float("nan"), "n": n, "k": 0}
    y = labels[m].astype(str).to_numpy()
    Zy = Z[m]
    classes, counts = np.unique(y, return_counts=True)
    k = len(classes)
    if k < 2:
        return {"bal_acc": float("nan"), "f1_macro": float("nan"),
                "chance": float("nan"), "n": n, "k": k}
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        return {"bal_acc": float("nan"), "f1_macro": float("nan"),
                "chance": float(1.0 / k), "n": n, "k": k}
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    res = cross_validate(clf, Zy, y, cv=cv,
                         scoring=("balanced_accuracy", "f1_macro"))
    return {"bal_acc": float(res["test_balanced_accuracy"].mean()),
            "f1_macro": float(res["test_f1_macro"].mean()),
            "chance": float(1.0 / k), "n": n, "k": k}


def factor_factor_maxcorr(Z):
    if Z.shape[1] < 2:
        return 0.0
    C = np.corrcoef(Z, rowvar=False)
    vals = np.abs(C[np.triu_indices_from(C, k=1)])
    return float(np.nanmax(vals)) if vals.size and np.isfinite(vals).any() else float("nan")


# ---------------- annotations (cov + labels, with the G-CIMP fold) ----------------
def load_annotations(proc_dir, samples):
    cov = pd.read_csv(os.path.join(proc_dir, "covariates.tsv"), sep="\t", index_col=0, dtype=str)
    lab = pd.read_csv(os.path.join(proc_dir, "labels.tsv"), sep="\t", index_col=0, dtype=str)
    ann = cov.reindex(samples).join(lab.reindex(samples), rsuffix="_lab")
    # G-CIMP-coded expression subtype -> Proneural, transcriptional score only
    if "transcriptional_subtype" in ann.columns:
        ann["transcriptional_subtype"] = ann["transcriptional_subtype"].replace(
            {"G-CIMP": "Proneural", "G_CIMP": "Proneural"})
    return ann


# ---------------- top-level: all label/factor metrics from Z ----------------
def score_fit(Z, var_pv, var_kv, ann, seed):
    """Return (metrics_dict, assoc_frame). metrics_dict holds ONLY the
    Z-derived metric fields; fit-level provenance (wall, mem, converged,
    var_expl_total, ...) is the caller's responsibility to merge in."""
    Z = np.asarray(Z, dtype=float)
    K_eff = int(Z.shape[1])
    recovery, decode, assoc_max = {}, {}, {}
    top_cov, tss_assoc, batch_factors = {}, {}, []
    ff_maxcorr = float("nan")
    assoc = pd.DataFrame()
    if K_eff > 0:
        for lab in CLUSTER_LABELS:
            if lab in ann.columns:
                recovery[lab] = cluster_scores(Z, ann[lab], seed)
                decode[lab] = decode_scores(Z, ann[lab], seed)
        assoc = factor_assoc(Z, ann)
        for lab in CLUSTER_LABELS:
            if lab in assoc.columns:
                col = assoc[lab].dropna()
                assoc_max[lab] = None if col.empty else float(col.max())
        for f in assoc.index:
            r = assoc.loc[f]
            if r.notna().any():
                top_cov[f] = str(r.idxmax())
        if "TSS" in assoc.columns:
            tss_assoc = {f: (None if pd.isna(v) else float(v)) for f, v in assoc["TSS"].items()}
        batch_factors = [f for f, c in top_cov.items()
                         if c == "TSS" and (tss_assoc.get(f) or 0.0) >= MIN_BATCH_R2]
        ff_maxcorr = factor_factor_maxcorr(Z)
    out = {
        "K_eff": K_eff,
        "decode": decode,
        "assoc_max": assoc_max,
        "recovery": recovery,
        "factor_top_covariate": top_cov,
        "factor_tss_assoc": tss_assoc,
        "batch_flagged_factors": batch_factors,
        "factor_factor_maxcorr": ff_maxcorr,
    }
    if var_pv is not None:
        out["var_expl_per_view"] = np.asarray(var_pv, dtype=float).tolist()
    return out, assoc
