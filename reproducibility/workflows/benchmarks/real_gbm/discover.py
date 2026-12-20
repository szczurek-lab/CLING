#!/usr/bin/env python3
"""
Analyse clinical and molecular annotations from a saved GBM embedding.

Use --clinical-only for the manuscript survival panels.
"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import scoring  # noqa: E402
from gbm_logrank import logrank2  # noqa: E402

GBM_DIR = _HERE.parent


# ---------------- helpers ----------------
def pick_npz(results_dir, method, seed):
    if seed is not None:
        p = results_dir / method / f"seed{seed}.npz"
        if not p.exists():
            sys.exit(f"{p} not found.")
        return p
    cand = sorted((results_dir / method).glob("seed*.npz"))
    if not cand:
        sys.exit(f"no seed*.npz under {results_dir / method}.")
    return cand[0]


def _match_similarity(Za, Zb):
    """Mean |correlation| of factors after optimal (label/sign-free) matching."""
    A = (Za - Za.mean(0)) / (Za.std(0) + 1e-9)
    B = (Zb - Zb.mean(0)) / (Zb.std(0) + 1e-9)
    C = np.abs(A.T @ B) / Za.shape[0]            # |corr| Ka x Kb
    ri, ci = linear_sum_assignment(-C)            # maximise matched correlation
    return float(C[ri, ci].mean())


def pick_medoid(results_dir, method):
    """Most-typical seed = highest mean matched factor-correlation to all others.
    Outcome-independent (uses only Z), so it does not bias the recovery figures."""
    paths = sorted((results_dir / method).glob("seed*.npz"))
    if not paths:
        sys.exit(f"no seed*.npz under {results_dir / method}.")
    if len(paths) == 1:
        return paths[0], np.array([1.0])
    Zs = [np.asarray(np.load(p, allow_pickle=True)["Z"], float) for p in paths]
    n = len(paths)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = _match_similarity(Zs[i], Zs[j])
    mean_sim = S.sum(1) / (n - 1)
    return paths[int(np.argmax(mean_sim))], mean_sim


def pick_by_elbo(results_dir, method):
    """Seed with the highest recorded final_elbo (None if no ELBO was captured)."""
    best_npz, best_elbo = None, -np.inf
    for fit in sorted((results_dir / method).glob("seed*.npz")):
        # Prefer the objective stored with the controlled fit. Legacy runs
        # put it in a separate JSON-lines log next to the NPZ.
        with np.load(fit, allow_pickle=False) as data:
            e = float(data["final_elbo"]) if "final_elbo" in data else None
        if e is None:
            log = fit.with_suffix(".jsonl")
            if not log.is_file():
                continue
            row = json.loads(log.read_text().splitlines()[-1])
            e = row.get("final_elbo")
        if e is not None and np.isfinite(e) and e > best_elbo:
            best_elbo, best_npz = e, fit
    return best_npz


def discrete_colors(values):
    cats = sorted({str(c) for c in pd.unique(values) if pd.notna(c)})
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    return {c: cmap(i % cmap.N) for i, c in enumerate(cats)}


def scatter_by(ax, x, y, labels, title, xlabel, ylabel):
    cols = discrete_colors(labels)
    s = labels.astype(str)
    for c, col in cols.items():
        m = (s == c).to_numpy() & np.isfinite(x) & np.isfinite(y)
        if m.any():
            ax.scatter(x[m], y[m], s=14, color=col, label=c, alpha=0.8, linewidths=0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6, markerscale=1.2, loc="best", frameon=False)


def embed_2d(Z):
    """UMAP if available, else t-SNE; returns (emb, name)."""
    try:
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z), "UMAP"
    except Exception:
        from sklearn.manifold import TSNE
        pp = max(5, min(30, (Z.shape[0] - 1) // 3))
        return TSNE(n_components=2, perplexity=pp, init="pca", random_state=0).fit_transform(Z), "t-SNE"


def top_factor(assoc, label):
    if label not in assoc.columns:
        return None
    col = assoc[label]
    if col.dropna().empty:
        return None
    return int(np.nanargmax(col.to_numpy()))


# ---------------- KM + log-rank (no external survival lib) ----------------
def km_curve(times, events):
    order = np.argsort(times, kind="mergesort")
    t, e = times[order], events[order]
    T, S, surv = [0.0], [1.0], 1.0
    for ut in np.unique(t[e == 1]):
        at_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            surv *= (1.0 - d / at_risk)
        T.append(float(ut))
        S.append(surv)
    return np.array(T), np.array(S)


def parse_survival(ann):
    if "OS_MONTHS" not in ann.columns or "OS_STATUS" not in ann.columns:
        return None
    months = pd.to_numeric(ann["OS_MONTHS"], errors="coerce").to_numpy()
    raw = ann["OS_STATUS"].astype(str).str.upper()
    event = (raw.str.contains("DECEAS") | raw.str.startswith("1")).to_numpy().astype(float)
    valid = np.isfinite(months) & ann["OS_STATUS"].notna().to_numpy() & (months >= 0)
    return months, event, valid


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--results-dir", default=str(GBM_DIR / "results"), type=Path)
    ap.add_argument("--proc-dir", default=str(GBM_DIR / "data" / "processed"), type=Path)
    ap.add_argument("--method", default="cling")
    ap.add_argument("--seed", default=None, type=int)
    ap.add_argument("--select", default="elbo", choices=["medoid", "elbo", "seed"],
                    help="representative-fit choice when --seed is not given (default elbo)")
    ap.add_argument("--out-dir", default=None, type=Path)
    ap.add_argument("--clinical-only", action="store_true",
                    help="draw the three clinical panels without the general embedding and confusion plots")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    rdir = Path(args.results_dir)
    sel = "seed" if args.seed is not None else args.select
    if sel == "seed":
        npz = pick_npz(rdir, args.method, args.seed)
    elif sel == "elbo":
        npz = pick_by_elbo(rdir, args.method)
        if npz is None:
            print("  [select=elbo] no saved final ELBO, selecting the medoid")
            sel = "medoid"
            npz, _ = pick_medoid(rdir, args.method)
    else:
        npz, _ = pick_medoid(rdir, args.method)
    seed = int(npz.stem.replace("seed", ""))
    d = np.load(npz, allow_pickle=True)
    Z = np.asarray(d["Z"], dtype=float)
    samples = [str(s) for s in d["samples"]]
    ann = scoring.load_annotations(Path(args.proc_dir), samples)
    K = Z.shape[1]
    plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white",
                         "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    out = args.out_dir or (Path(args.results_dir) / "summary" / "discover")
    out.mkdir(parents=True, exist_ok=True)
    print(f"discover: {args.method} seed{seed} [select={sel}]  K_eff={K}  N={len(samples)}  -> {out}")

    assoc = scoring.factor_assoc(Z, ann)
    f_gcimp = top_factor(assoc, "gcimp")
    f_idh = top_factor(assoc, "idh1")
    f_sub = top_factor(assoc, "transcriptional_subtype")
    f_strong = f_gcimp if f_gcimp is not None else (f_idh if f_idh is not None else 0)
    fx = f_strong
    fy = f_sub if (f_sub is not None and f_sub != fx) else (1 if fx == 0 else 0)
    print(f"  strong G-CIMP/IDH axis = factor_{fx + 1}; subtype axis = factor_{fy + 1}")
    summary = [f"fit={args.method} seed{seed} (select={sel}) K_eff={K} N={len(samples)}",
               f"strong G-CIMP/IDH axis = factor_{fx + 1}; subtype axis = factor_{fy + 1}"]

    if not args.clinical_only:
        # 1) EMBEDDING ----------------------------------------------------------
        color_labels = [l for l in ["transcriptional_subtype", "gcimp",
                                     "methylation_status", "idh1"] if l in ann.columns]
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        axes = axes.ravel()
        for ax, lab in zip(axes[:2], color_labels[:2]):
            scatter_by(ax, Z[:, fx], Z[:, fy], ann[lab],
                       f"factors coloured by {lab}", f"factor_{fx + 1}", f"factor_{fy + 1}")
        emb, ename = embed_2d(Z)
        for ax, lab in zip(axes[2:], [c for c in ["transcriptional_subtype", "TSS"] if c in ann.columns]):
            scatter_by(ax, emb[:, 0], emb[:, 1], ann[lab],
                       f"{ename}(Z) coloured by {lab}", f"{ename}-1", f"{ename}-2")
        fig.suptitle(f"Factor-space embedding -- {args.method} (recovery view)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_embedding.{ext}")
        plt.close(fig)
        summary.append(f"embedding: factor_{fx + 1} x factor_{fy + 1} + {ename}(Z)")

        # 2) PARTITION RECOVERY: CV-predicted vs true (K-robust) ----------------
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, lab in zip(axes, [c for c in ["transcriptional_subtype", "methylation_status"]
                                  if c in ann.columns]):
            y = ann[lab]
            m = y.notna().to_numpy()
            yk = y[m].astype(str).to_numpy()
            classes = sorted(set(yk))
            ns = int(min(5, pd.Series(yk).value_counts().min())) if classes else 0
            if len(classes) < 2 or m.sum() < 20 or ns < 2:
                ax.set_visible(False)
                continue
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced"))
            cv = StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed)
            pred = cross_val_predict(clf, Z[m], yk, cv=cv)
            ba = balanced_accuracy_score(yk, pred)
            f1 = f1_score(yk, pred, average="macro")
            cm = confusion_matrix(yk, pred, labels=classes).astype(float)
            cm /= cm.sum(axis=1, keepdims=True).clip(min=1)        # row-normalised = recall
            ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=1)
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=7)
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(classes, fontsize=7)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            for (yy, xx), v in np.ndenumerate(cm):
                ax.text(xx, yy, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.5 else "black")
            ax.set_title(f"{lab}\nCV decode bal-acc={ba:.3f}  macro-F1={f1:.3f}")
            cnts = pd.Series(yk).value_counts()
            summary.append(f"partition_recovery[{lab}]: bal-acc={ba:.3f} macroF1={f1:.3f} "
                           f"(k={len(classes)}; " + ", ".join(f"{c}={int(cnts[c])}" for c in classes) + ")")
            if lab == "methylation_status":
                missing = [f"CL_{i}" for i in range(1, 7) if f"CL_{i}" not in classes]
                if missing:
                    summary.append(f"  caption[methylation_status]: {len(classes)} classes shown; "
                                   f"{', '.join(missing)} absent in the affy+hm27 N={int(m.sum())} subset")
        fig.suptitle("Known-partition recovery: cross-validated predicted vs true (K-robust)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_confusion.{ext}")
        plt.close(fig)

    # 3) SINGLE-FACTOR DICHOTOMY on the strong axis vs G-CIMP ---------------
    if "gcimp" in ann.columns:
        x = Z[:, f_strong].reshape(-1, 1)
        gm = GaussianMixture(n_components=2, random_state=seed).fit(x)
        comp = gm.predict(x)
        gc = ann["gcimp"]                       # keep NaN as NaN (don't stringify yet)
        m = gc.notna().to_numpy()               # real G-CIMP calls only
        y = gc.astype(str)
        acc = float("nan")
        if m.sum() > 5 and gc[m].nunique() == 2:
            yk = (gc[m].astype(str).to_numpy() == "G-CIMP").astype(int)
            acc = float(max(np.mean(comp[m] == yk), np.mean((1 - comp[m]) == yk)))
            summary.append(f"dichotomy: factor_{f_strong + 1} 2-comp GMM vs G-CIMP acc={acc:.3f}")
        fig, ax = plt.subplots(figsize=(5.25, 3.6))
        bins = np.histogram_bin_edges(x.ravel(), bins=36)
        for c in sorted(gc[m].unique()):
            col = "#e07b39" if c == "G-CIMP" else "#1f4e79"
            mm = (y == c).to_numpy() & m
            ax.hist(Z[mm, f_strong], bins=bins, alpha=0.80, color=col, label=f"{c} (n={int(mm.sum())})")
        xs = np.linspace(Z[:, f_strong].min(), Z[:, f_strong].max(), 200).reshape(-1, 1)
        # Put the fitted density on the histogram count scale.
        ax.plot(xs.ravel(), m.sum() * np.diff(bins)[0] * np.exp(gm.score_samples(xs)),
                color="black", lw=1.2)
        ax.set_xlabel(f"Factor {f_strong + 1} score")
        ax.set_ylabel("Patients")
        ttl = f"Factor {f_strong + 1} by G-CIMP status"
        if np.isfinite(acc):
            ttl += f" (agreement {acc:.3f})"
        ax.set_title(ttl, fontsize=10.5, weight="bold")
        ax.legend(fontsize=9, frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_dichotomy.{ext}")
        plt.close(fig)

    # 4) SURVIVAL by the strong axis (mixture and median splits) -------------------------
    surv = parse_survival(ann)
    if surv is not None:
        months, event, valid = surv
        fac = Z[:, f_strong]
        m = valid & np.isfinite(fac)
        if m.sum() >= 20 and event[m].sum() >= 5:
            # Stratify by the factor's own 2-component structure (unsupervised,
            # outcome-independent), which ISOLATES the small G-CIMP/IDH arm --
            # a median split halves the cohort and dilutes that high-survival
            # group. Also report the median-split p for transparency.
            gm_s = GaussianMixture(n_components=2, random_state=seed).fit(fac[m].reshape(-1, 1))
            lab_s = gm_s.predict(fac[m].reshape(-1, 1))
            hi = int(np.argmax(gm_s.means_.ravel()))     # higher-mean comp = G-CIMP-like arm
            grp = (lab_s == hi).astype(int)
            t, e = months[m], event[m]
            chi2, p = logrank2(t, e, grp)
            grp_med = (fac[m] > np.median(fac[m])).astype(int)
            _, p_med = logrank2(t, e, grp_med)
            # KM curves + a numbers-at-risk strip aligned to the x-ticks.
            tmax = float(t.max())
            step = 20.0 if tmax > 60 else (10.0 if tmax > 20 else 5.0)
            ticks = list(np.arange(0.0, tmax + 0.5 * step, step))
            fig = plt.figure(figsize=(6, 4.75))
            gs = fig.add_gridspec(2, 1, height_ratios=[4.4, 1.0], hspace=0.08)
            ax = fig.add_subplot(gs[0])
            axr = fig.add_subplot(gs[1], sharex=ax)
            arms = [(0, f"Factor {f_strong + 1} low", "#1f4e79"),
                    (1, f"Factor {f_strong + 1} high", "#e07b39")]
            for gval, name, col in arms:
                gmask = grp == gval
                T, S = km_curve(t[gmask], e[gmask])
                ax.step(T, S, where="post", color=col, lw=1.6,
                        label=f"{name} (n={int(gmask.sum())}, events={int(e[gmask].sum())})")
            ax.set_ylim(0, 1.02)
            ax.set_ylabel("Survival probability")
            ax.set_title(f"Survival by factor {f_strong + 1} mixture group\n"
                         f"Log-rank p = {p:.2e}   (median split p = {p_med:.3f})", fontsize=10)
            ax.legend(fontsize=8, frameon=False)
            ax.tick_params(labelbottom=False)
            for gval, _n, col in arms:
                yy = 0.66 if gval == 0 else 0.24
                for tt in ticks:
                    axr.text(tt, yy, str(int(np.sum((grp == gval) & (t >= tt)))),
                             ha="center", va="center", fontsize=8, color=col)
            axr.set_xticks(ticks)
            axr.set_xlim(-0.4 * step, tmax + 0.4 * step)
            axr.set_ylim(0, 1)
            axr.set_yticks([0.66, 0.24])
            axr.set_yticklabels(["Low", "High"], fontsize=8)
            axr.set_ylabel("At risk", fontsize=9)
            axr.set_xlabel("Overall survival (months)")
            axr.tick_params(left=False)
            for sp in ("top", "right", "left"):
                axr.spines[sp].set_visible(False)
            for ext in ("pdf", "png"):
                fig.savefig(out / f"fig_survival.{ext}")
            plt.close(fig)
            summary.append(f"survival: KM by factor_{f_strong + 1} 2-comp split, log-rank p={p:.2e} "
                           f"(median-split p={p_med:.2e}; n={int(m.sum())}, events={int(e.sum())})")
            try:
                from lifelines import CoxPHFitter
                # HR per 1 SD of the factor (interpretable, scale-free). Report the
                # crude effect (matches the log-rank story) and, if age is present,
                # the age-adjusted effect -- both with 95% CIs. Age correlates with
                # the IDH/G-CIMP axis, so the adjusted HR is attenuated vs crude.
                fac_z = (fac[m] - np.nanmean(fac[m])) / (np.nanstd(fac[m]) + 1e-12)

                def _cox(extra):
                    dd = pd.DataFrame({"T": t, "E": e, "factor": fac_z, **extra}).dropna()
                    r = CoxPHFitter().fit(dd, "T", "E").summary.loc["factor"]
                    return (float(r["exp(coef)"]), float(r["exp(coef) lower 95%"]),
                            float(r["exp(coef) upper 95%"]), float(r["p"]), int(len(dd)))

                hr, lo, hi, pc, nc = _cox({})
                summary.append(f"survival(Cox, per-SD): crude HR={hr:.3f} "
                               f"(95% CI {lo:.3f}-{hi:.3f}) p={pc:.2e}  n={nc}")
                if "AGE" in ann.columns:
                    age = pd.to_numeric(ann["AGE"], errors="coerce").to_numpy()[m]
                    hra, loa, hia, pca, na = _cox({"age": age})
                    summary.append(f"survival(Cox, per-SD): age-adjusted HR={hra:.3f} "
                                   f"(95% CI {loa:.3f}-{hia:.3f}) p={pca:.2e}  n={na}")
                # Binary high-vs-low group HR (matches the two KM arms): crude + age-adjusted.
                try:
                    def _coxg(extra):
                        dd = pd.DataFrame({"T": t, "E": e, "arm": grp.astype(float), **extra}).dropna()
                        r = CoxPHFitter().fit(dd, "T", "E").summary.loc["arm"]
                        return (float(r["exp(coef)"]), float(r["exp(coef) lower 95%"]),
                                float(r["exp(coef) upper 95%"]), float(r["p"]), int(len(dd)))
                    ghr, glo, ghi, gpc, gnc = _coxg({})
                    summary.append(f"survival(Cox, group high-vs-low): crude HR={ghr:.3f} "
                                   f"(95% CI {glo:.3f}-{ghi:.3f}) p={gpc:.2e}  n={gnc}")
                    if "AGE" in ann.columns:
                        age_g = pd.to_numeric(ann["AGE"], errors="coerce").to_numpy()[m]
                        ghra, gloa, ghia, gpca, gna = _coxg({"age": age_g})
                        summary.append(f"survival(Cox, group high-vs-low): age-adjusted HR={ghra:.3f} "
                                       f"(95% CI {gloa:.3f}-{ghia:.3f}) p={gpca:.2e}  n={gna}")
                except Exception as exg:
                    summary.append(f"survival(Cox, group): skipped ({type(exg).__name__})")
            except Exception as ex:
                summary.append(f"survival(Cox): skipped ({type(ex).__name__}; pip install lifelines for HR)")
        else:
            summary.append("survival: skipped (too few samples/events with OS)")
    else:
        summary.append("survival: skipped (OS_MONTHS/OS_STATUS not in covariates.tsv)")

    # 5) IMPUTATION of a partially-missing label (IDH) from Z ---------------
    if "idh1" in ann.columns:
        # Binarise to MUT vs WT (collapse R132x subtypes): the biologically
        # meaningful impute target, and rare subtypes (a class of size 1) no
        # longer silently break stratified CV.
        s = ann["idh1"].astype(str).str.upper()
        is_mut = s.str.contains(r"R\d", regex=True, na=False)
        is_wt = s.isin(["WT", "WILDTYPE", "WILD-TYPE", "WILD TYPE", "0", "NORMAL"])
        ybin = pd.Series(index=ann.index, dtype=object)
        ybin[is_mut.to_numpy()] = "MUT"
        ybin[is_wt.to_numpy()] = "WT"        # anything else (+ original NaN) stays missing
        labeled = ybin.notna().to_numpy()
        classes = sorted(set(ybin[labeled].astype(str)))
        if labeled.sum() >= 20 and len(classes) == 2 and (~labeled).sum() > 0:
            yk = ybin[labeled].astype(str).to_numpy()
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced"))
            mc = int(pd.Series(yk).value_counts().min())
            ns = int(min(5, mc))
            cv_acc = float("nan")
            if ns >= 2:
                cv = StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed)
                cv_acc = float(cross_val_score(clf, Z[labeled], yk, cv=cv,
                                               scoring="balanced_accuracy").mean())
            clf.fit(Z[labeled], yk)
            vc = pd.Series(clf.predict(Z[~labeled])).value_counts().to_dict()
            summary.append(f"imputation(IDH mut/WT): CV bal-acc on labelled={cv_acc:.3f} "
                           f"({int(labeled.sum())} labelled); predicted {int((~labeled).sum())} missing -> {vc}")
            # Display predictions from all retained factors along the G-CIMP factor.
            fac_imp = Z[:, f_strong]
            pred_unlab = clf.predict(Z[~labeled])
            palette = {"WT": "#1f4e79", "MUT": "#c0392b"}
            fig, ax = plt.subplots(figsize=(5.25, 3.6))
            bins = np.histogram_bin_edges(fac_imp[labeled], bins=36)
            for cls in classes:
                mm = (ybin.to_numpy() == cls) & labeled
                ax.hist(fac_imp[mm], bins=bins, density=True, alpha=0.70,
                        color=palette.get(cls, "grey"),
                        label=f"labelled {cls} (n={int(mm.sum())})")
            xu = fac_imp[~labeled]
            ylo, yhi = ax.get_ylim()
            off = 0.04 * (yhi - ylo)
            for cls in classes:
                selm = (pred_unlab == cls)
                if selm.any():
                    ax.plot(xu[selm], np.full(selm.sum(), ylo - off), marker="|",
                            ls="none", ms=12, color=palette.get(cls, "grey"),
                            label=f"imputed {cls} (n={int(selm.sum())})")
            ax.set_ylim(ylo - 2 * off, yhi)
            ax.set_xlabel(f"Factor {f_strong + 1} score")
            ax.set_ylabel("Density (labelled)")
            ax.set_title(f"IDH1 prediction using {Z.shape[1]} factors", fontsize=10.5, weight="bold")
            ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.0))
            for ext in ("pdf", "png"):
                fig.savefig(out / f"fig_imputation.{ext}")
            plt.close(fig)
        else:
            summary.append("imputation(IDH): skipped (no missing, or not 2-class after binarising)")

    print("\n".join("  " + s for s in summary))
    (out / "discover_summary.txt").write_text("\n".join(summary) + "\n")
    print(f"\nwrote figures + discover_summary.txt to {out}")
    print("NOTE: recovery view -- factors recapitulate known structure; extra substructure is hypothesis-generating only.")


if __name__ == "__main__":
    main()
