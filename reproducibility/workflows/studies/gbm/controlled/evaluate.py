"""Recompute the original-cohort summaries. All classifiers are evaluation steps."""

import itertools
import os
import sys
import warnings
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.exceptions import ConvergenceWarning
from studies.gbm.controlled.clinical import age_table, clinical, representative_clinical
from studies.gbm.controlled.gbm_common import (
    LABELS,
    METHODS,
    SETTINGS,
    TARGETS,
    VIEWS,
    Cohort,
    D,
    N,
    check,
    fit,
    keep_at,
    manifest,
    publish,
    reconstruction,
    reference,
    save,
    unit,
)
from threadpoolctl import threadpool_limits


def bh(p):
    p = np.asarray(p, dtype=float)
    check(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), "Invalid testing family")
    idx = np.argsort(p)
    raw = p[idx] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(p)
    q[idx] = np.minimum.accumulate(raw[::-1])[::-1].clip(0, 1)
    return q


def tests(table):
    rows = []
    for kind, label, m in itertools.product(
        ("decode_balacc", "assocmax"), LABELS, ("mofa", "muvi", "pca")
    ):
        field = f"{kind}_{label}"
        wide = table.pivot(index="seed", columns="method", values=field)
        diff = (wide.cling - wide[m]).to_numpy(float)
        check(len(diff) == 25 and np.isfinite(diff).all(), "Incomplete 25-pair comparison")
        # All-zero pairs are a complete tie. Preserve the 24-test BH family.
        p = (
            1.0
            if not np.any(diff)
            else stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue
        )
        rows.append(
            dict(
                metric=field,
                method=m,
                n_pairs=len(diff),
                median_diff=np.median(diff),
                mean_diff=diff.mean(),
                wilcoxon_p=p,
                positive=int((diff > 0).sum()),
                ties=int((diff == 0).sum()),
            )
        )
    df = pd.DataFrame(rows)
    check(len(df) == 24, "Incomplete BH family")
    df["q_bh"] = bh(df.wilcoxon_p)
    df["stars"] = np.select(
        [df.q_bh < 0.001, df.q_bh < 0.01, df.q_bh < 0.05], ["***", "**", "*"], default=""
    )
    return df


def tost(table):
    rows = []
    for key in ("assocmax_gcimp", "assocmax_methylation_status", "second_meth"):
        a = table.pivot(index="seed", columns="method", values=key)[["cling", "sofa"]].dropna()
        d = a.cling - a.sofa
        check(len(d) >= 2, "Insufficient paired CLING and SOFA candidates")
        row = dict(
            metric=key,
            n=len(d),
            cling=a.cling.mean(),
            sofa=a.sofa.mean(),
            difference=d.mean(),
            wilcoxon_p=stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
        )
        for margin in (0.01, 0.02, 0.05):
            row[f"tost_p_{margin}"] = max(
                stats.ttest_1samp(d, -margin, alternative="greater").pvalue,
                stats.ttest_1samp(d, margin, alternative="less").pvalue,
            )
        lo, hi = stats.t.interval(0.90, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        row.update(ci90_low=lo, ci90_high=hi)
        rows.append(row)
    return pd.DataFrame(rows)


def axes(a, z):
    axis = int(np.nanargmax(a.gcimp))
    ok = (a.gcimp < 0.10) & (a.idh1 < 0.10) & a.methylation_status.notna()
    ok.iloc[axis] = False
    j = int(np.nanargmax(a.methylation_status.where(ok))) if ok.any() else None
    r = float(np.corrcoef(z[:, axis], z[:, j])[0, 1]) if j is not None else np.nan
    meth = float(a.methylation_status.iloc[j]) if j is not None else np.nan
    return dict(
        axis_factor=axis + 1,
        axis_gcimp=a.gcimp.iloc[axis],
        axis_meth=a.methylation_status.iloc[axis],
        second_factor=j + 1 if j is not None else None,
        second_meth=meth,
        second_gcimp=a.gcimp.iloc[j] if j is not None else np.nan,
        second_idh1=a.idh1.iloc[j] if j is not None else np.nan,
        second_program=bool(meth >= 0.40),
        orth_r=r,
        abs_orth_r=abs(r),
        orthogonal=bool(meth >= 0.40 and abs(r) <= 0.10),
    )


def score(c, rec, d, main):
    m, s = rec["method"], rec["seed"]
    z = d["z"]
    metrics, a = c.score.score_fit(z, None, d["r"][d["idx"]], c.ann, s)
    row = {
        k: rec[k]
        for k in (
            "method",
            "seed",
            "setting",
            "fit_seconds",
            "peak_mib",
            "node",
            "position",
            "qualified",
            "reason",
            "steps",
        )
    }
    row.update(
        K_eff=z.shape[1],
        K_max=d["full"].shape[1],
        final_elbo=d["elbo"],
        hash=rec["sha"],
        factor_factor_maxcorr=metrics["factor_factor_maxcorr"],
        n_batch_flagged=len(metrics["batch_flagged_factors"]),
        max_tss_assoc=a.TSS.max(),
        **reconstruction(c, d),
        **axes(a, z),
    )
    for k in LABELS:
        ref = c.threshold.categorical_association(c.ann[k], z)
        check(np.max(abs(a[k].to_numpy() - ref)) < 1e-8, "Association cross-check failed")
        check(
            metrics["assoc_max"][k] is not None and abs(metrics["assoc_max"][k] - ref.max()) < 1e-8,
            "Incorrect maximum single-factor association",
        )
        row.update(
            {
                f"assocmax_{k}": metrics["assoc_max"][k],
                f"unfiltered_max_{k}": float(ref.max()),
                f"decode_balacc_{k}": metrics["decode"][k]["bal_acc"],
                f"decode_f1_{k}": metrics["decode"][k]["f1_macro"],
                f"ari_{k}": metrics["recovery"][k]["ari"],
                f"nmi_{k}": metrics["recovery"][k]["nmi"],
                f"label_n_{k}": metrics["decode"][k]["n"],
            }
        )
    check(all(np.isfinite(row["decode_balacc_" + k]) for k in LABELS), "Invalid classifier score")
    if main:
        for mode in ["full", "single"]:
            row["non_gcimp_" + mode] = c.residual.score(z[c.use], c.target, c.splits, mode)
    a = a.reset_index(drop=True)
    a.insert(0, "factor", np.arange(1, len(a) + 1))
    a.insert(0, "seed", s)
    a.insert(0, "method", m)
    return row, a


def thresholds(c, d, m, s):
    assoc = pd.DataFrame(
        {
            key: c.threshold.categorical_association(c.ann[key], d["full"])
            for key in ("gcimp", "idh1", "methylation_status")
        }
    )
    # Test the original, unpruned per-view criterion. Inactive coordinates do not
    # participate in any positive cutoff. At 0% use every model column.
    rows = []
    for cut in (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05):
        ii = keep_at(d["r"], cut)
        a = assoc.iloc[ii].reset_index(drop=True)
        z = d["full"][:, ii]
        labels = axes(a, z)
        rows.append(
            dict(
                method=m,
                seed=s,
                threshold=cut,
                K_kept=len(ii),
                n_varying=int((np.ptp(z, axis=0) > 0).sum()),
                fallback=bool(cut > 0 and d["r"].max() < cut),
                max_gcimp=a.gcimp.max(),
                max_methylation=a.methylation_status.max(),
                second_detected=labels["second_program"],
                second_meth=labels["second_meth"],
            )
        )
    return rows


def summaries(d):
    res = []
    for key, g in d.groupby("method", sort=False):
        for metric in [
            "K_eff",
            "var_expr",
            "var_meth",
            "var_retained_expr",
            "var_retained_meth",
            "n_batch_flagged",
            "max_tss_assoc",
            "factor_factor_maxcorr",
            "fit_seconds",
            "peak_mib",
            "non_gcimp_full",
            "non_gcimp_single",
            *[
                f"{p}_{k}"
                for p in ("assocmax", "decode_balacc", "decode_f1", "ari", "nmi")
                for k in LABELS
            ],
        ]:
            v = g[metric]
            check(len(v) == 25 and np.isfinite(v).all(), "Incomplete method summary " + metric)
            res.append(
                dict(
                    method=key,
                    metric=metric,
                    n=len(v),
                    mean=v.mean(),
                    sd=v.std(),
                    median=v.median(),
                    minimum=v.min(),
                    maximum=v.max(),
                )
            )
    return pd.DataFrame(res)


def figures4(d):
    result = []
    for key, g in d.groupby("method", sort=False):
        good = g[g.second_program]
        row = dict(method=key, n=len(g), n_found=len(good), n_orthogonal=int(g.orthogonal.sum()))
        for v in ["second_meth", "abs_orth_r"]:
            row[v + "_mean"] = good[v].mean()
            row[v + "_population_sd"] = good[v].std(ddof=0)
            row[v + "_sample_sd"] = good[v].std(ddof=1)
        result.append(row)
    return pd.DataFrame(result)


def survival_summary(df):
    rows = []
    fields = (
        "gcimp_factor_mixture_vs_gcimp_accuracy",
        "gcimp_factor_minority_n",
        "minority_arm_hr_age",
        "gcimp_factor_c_factor",
        "gcimp_factor_c_split",
    )
    for m, g in df.groupby("method", sort=False):
        check(
            len(g) == 25 and np.isfinite(g[list(fields)].to_numpy()).all(),
            "Invalid survival summary",
        )
        med = g.sort_values("minority_arm_hr_age").iloc[12]
        row = dict(
            method=m,
            n=len(g),
            median_hr_seed=int(med.seed),
            ci95_low=med.minority_arm_hr_age_low,
            ci95_high=med.minority_arm_hr_age_high,
            perfect_fits=int(g.gcimp_factor_mixture_vs_gcimp_accuracy.eq(1).sum()),
            all_events_known_count_min=int(g.minority_arm_hr_age_n.min()),
            exact_on_joint_labels=int(g.minority_label_mismatches.eq(0).sum()),
        )
        for key in fields:
            row[key] = g[key].median()
            row[key + "_min"] = g[key].min()
            row[key + "_max"] = g[key].max()
        rows.append(row)
    return pd.DataFrame(rows)


def significance(c, z):
    cat = ["tss"] + c.fig.FIGURE_CATEGORICAL
    num = c.fig.FIGURE_NUMERIC
    cols = c.fig.resolve_covariates(cat + num, c.ann, verbose=False)
    rows = []
    for label in cat + num:
        if label not in cols:
            continue
        y = c.ann[cols[label]].copy()
        if label in num:
            y = pd.to_numeric(y, errors="coerce")
        ok = y.notna().to_numpy()
        vals = y.iloc[np.flatnonzero(ok)].to_numpy()
        for i, col in enumerate(z.T):
            x = col[ok]
            if label in cat:
                groups = [x[vals == v] for v in np.unique(vals)]
                groups = [u for u in groups if len(u) >= 2]
                check(len(groups) > 1, "No valid ANOVA groups")
                p = stats.f_oneway(*groups).pvalue
                rho = np.nan
                n = sum(map(len, groups))
            else:
                rho, p = stats.spearmanr(x, vals.astype(float))
                n = len(vals)
            rows.append(dict(covariate=label, factor=i + 1, n=n, spearman=rho, p=p))
    out = pd.DataFrame(rows)
    out["q"] = bh(out.p)
    return out


def stability(fits, ref):
    """C.13 uses independently matched closest expression loadings, no assignment constraint."""

    def weights(f):
        a = f["w"][0][:, f["idx"]]
        return a / (np.linalg.norm(a, axis=0) + 1.0e-12)

    w = weights(fits[ref])
    rows = []
    for s, d in fits.items():
        if s == ref:
            continue
        sims = w.T @ weights(d)
        for i, j in enumerate(abs(sims).argmax(1)):
            rows.append(
                dict(
                    seed=s,
                    factor=i + 1,
                    matched_idx=j + 1,
                    signed_cos=sims[i, j],
                    abscos=abs(sims[i, j]),
                )
            )
    d = pd.DataFrame(rows)
    summary = []
    for k, g in d.groupby("factor"):
        v = g.abscos
        check(len(g) == 24 and v.max() <= 1 + 1e-12, "Loading matches incomplete")
        summary.append(
            dict(
                factor=k,
                selected=k in TARGETS,
                n_seeds=len(g),
                n_found=int((v >= 0.8).sum()),
                mean_abscos=v.mean(),
                sd_population=v.std(ddof=0),
                sd_sample=v.std(),
                min_abscos=v.min(),
                same_index=int(g.matched_idx.eq(k).sum()),
                distinct_indices=g.matched_idx.nunique(),
            )
        )
    return d, pd.DataFrame(summary)


def representative(c, fits, ref):
    d = fits[ref]
    z = d["z"]
    a = c.score.factor_assoc(z, c.ann)
    axis = axes(a, z)
    i, j = axis["axis_factor"], axis["second_factor"]
    ac = age_table(z, c.ann)
    check(
        np.max(abs(ac.ranked_age_score_adj_R2.to_numpy() - a.AGE.to_numpy())) < 1e-10,
        "Age effect size",
    )
    pairs, stab = stability(fits, ref)
    w = [b[:, d["idx"]] for b in d["w"]]
    corr = np.corrcoef(z.T)
    cos = [unit(x).T @ unit(x) for x in w]
    comparisons = []
    for f, h in itertools.combinations(range(1, z.shape[1] + 1), 2):
        comparisons.append(
            dict(
                factor_a=f,
                factor_b=h,
                both_selected=f in TARGETS and h in TARGETS,
                r=corr[f - 1, h - 1],
                expression_cos=cos[0][f - 1, h - 1],
                methylation_cos=cos[1][f - 1, h - 1],
            )
        )
    comparisons = pd.DataFrame(comparisons)
    clinical_info = representative_clinical(z, c.ann, i, j, ref)
    high = comparisons.r.abs().idxmax()
    active = comparisons[comparisons.both_selected]
    hinfo = dict(
        n_factor_pairs=len(comparisons),
        above_030=int(comparisons.r.abs().gt(0.30).sum()),
        max_abs_r=abs(comparisons.loc[high, "r"]),
        strongest_pair=comparisons.loc[high, ["factor_a", "factor_b"]].tolist(),
        n_selected_high=int(stab.selected.sum()),
        best_subtype=int(a.transcriptional_subtype.argmax() + 1),
        second_found=axis["second_program"],
        gcimp_factor=i,
        second_factor=j,
        second_r=axis["orth_r"] if j is not None else None,
        second_adj_r2=axis["second_meth"] if j is not None else None,
    )
    if len(active):
        t = active.loc[active.r.abs().idxmax()]
        hinfo.update(
            max_abs_r_selected=abs(t.r), strongest_selected=[int(t.factor_a), int(t.factor_b)]
        )
    # Keep only gene names and aggregate group summaries, never patient rows.
    genes = []
    for view, weights in zip(VIEWS, w):
        for k, vec in enumerate(weights.T, 1):
            order = np.argsort(-abs(vec), kind="stable")
            for rank, p in enumerate(order, 1):
                name = c.features[view][p]
                if rank <= 30 or (
                    view == "methylation"
                    and name in ("HOXD11", "SOX17", "FOXD3", "VAX1", "HOXD12", "HOXD3", "HOXD4")
                ):
                    genes.append(dict(view=view, factor=k, gene=name, rank=rank, loading=vec[p]))
    boxes = []
    for lab in ("transcriptional_subtype", "methylation_status", "gcimp"):
        for level in sorted(c.ann[lab].dropna().unique()):
            sel = (c.ann[lab] == level).to_numpy()
            for k, vec in enumerate(z.T, 1):
                y = vec[sel]
                lo, med, hi = np.quantile(y, [0.25, 0.5, 0.75])
                boxes.append(
                    dict(
                        factor=k,
                        covariate=lab,
                        level=level,
                        n=len(y),
                        mean=y.mean(),
                        sd=y.std(ddof=1),
                        q1=lo,
                        median=med,
                        q3=hi,
                    )
                )
    return dict(
        all_factor_pairs=comparisons,
        loading_matches=pairs,
        table_C13=stab,
        figure_C16=significance(c, z),
        age=ac,
        top_genes=genes,
        boxplots=boxes,
    ), dict(**clinical_info, **hinfo)


def traces(rec, d):
    """Independently replay decisions from saved summaries, without refitting."""
    import math

    q = rec["solver"]
    log = q["log"]
    trace = q["trace"]
    check(len(log) == len(trace) == q["n_iterations"] // 250, "Incomplete checkpoint trace")
    check(
        trace[-1]["kept"] == np.flatnonzero(d["r"].max(axis=1) >= 0.01).tolist(),
        "Final retained set differs",
    )
    n = 2 * N * D
    angle = math.acos(0.9999)
    first = standard = None
    ok = []
    streak = 0
    rows = [dict(seed=rec["seed"], sweep=0, elbo=q["initial"], block=None, retained=None)]
    for j, (step, value, passed) in enumerate(log):
        row = trace[j]
        check(
            np.isfinite(value)
            and step == row["t"] == 250 * (j + 1)
            and row["kept"] == np.flatnonzero(np.asarray(row["r"]) >= 0.01).tolist(),
            "Invalid checkpoint",
        )
        if j:
            old = log[j - 1][1]
            gap = value - old
            metrics = row["d"]
            tol = max(1e-10 * n, 128 * np.finfo(float).eps * abs(old))
            eligible = (
                metrics["valid"]
                and metrics["same_raw"]
                and bool(row["kept"])
                and (
                    row["kept"] == trace[j - 1]["kept"]
                    and -tol <= gap
                    and abs(gap) < 5e-7 * 250 * n
                )
            )
            ok.append(
                [math.acos(min(1.0, max(-1.0, metrics[x]))) for x in ("Z_min", "W_min")]
                + [metrics["full_drift"], metrics["retained_drift"]]
                if eligible
                else None
            )
        decision = None
        if not step % 2000:
            decision = False
            if len(ok) == 8 and all(x is not None for x in ok):
                blocks = [[math.fsum(t) for t in zip(*p)] for p in (ok[:4], ok[4:])]
                a, b = (max(p[:2]) for p in blocks)
                decision = max(a, b) <= angle and max(max(p[2:]) for p in blocks) <= 0.001
            streak = streak + 1 if decision else 0
            if streak >= 3 and standard is None:
                standard = step
            if (
                decision
                and first is None
                and (
                    streak >= 3
                    or (
                        b <= 0.1 * angle
                        and (b <= 0.5 * a or b < 1.0e-6)
                        and abs(value - log[j - 4][1]) < 1e-8 * 1000 * n
                    )
                )
            ):
                first = step
            ok = []
        check(decision == passed, "Replay of stopping checks disagrees")
        rows.append(
            dict(seed=rec["seed"], sweep=step, elbo=value, block=passed, retained=len(row["kept"]))
        )
    check(
        q["quick"] == first
        and q["standard"] == standard
        and (
            (first == q["n_iterations"] and rec["qualified"])
            or (first is None and q["reason"] == "cap" and not rec["qualified"])
        ),
        "Stopping decision inconsistent",
    )
    return rows


def sensitivity_rows(frame):
    rows = []
    for setting, g in frame.groupby("setting", sort=False):
        for subset, h in [("all", g), ("matched_0_9", g[g.seed < 10])]:
            for mode in ("attempted", "qualified"):
                z = h if mode == "attempted" else h[h.qualified.eq(True)]
                row = dict(
                    setting=setting,
                    subset=subset,
                    mode=mode,
                    n=len(z),
                    attempted=len(h),
                    max_K=SETTINGS[setting][0],
                    expected_delta=SETTINGS[setting][1] / SETTINGS[setting][2],
                )
                for name in [
                    "K_eff",
                    "steps",
                    "fit_seconds",
                    "peak_mib",
                    "var_expr",
                    "var_meth",
                    "n_batch_flagged",
                    "factor_factor_maxcorr",
                    "max_tss_assoc",
                    *[
                        prefix + "_" + label
                        for prefix in ("assocmax", "decode_balacc", "ari", "nmi")
                        for label in LABELS
                    ],
                ]:
                    row[name + "_mean"] = z[name].astype(float).mean()
                    row[name + "_sd"] = z[name].astype(float).std()
                rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(c):
    collect = []
    for setting in SETTINGS:
        records = manifest(setting)
        for (m, s), rec in records.items():
            if m != "cling":
                continue
            d = fit(c, rec)
            row, _ = score(c, rec, d, False)
            traces(rec, d)
            collect.append(row)
        print("Validated setting", setting, flush=True)
    table = pd.DataFrame(collect)
    check(len(table) == 105, "Expected 25 primary and 80 sensitivity fits")
    changes = []
    for setting in list(SETTINGS)[1:]:

        def paired(k):
            return (
                table[(table.setting == k) & (table.seed < 10)]
                .sort_values("seed")
                .set_index("seed")
            )

        t = paired("gbm")
        u = paired(setting)
        good = t.qualified.eq(True) & u.qualified.eq(True)
        for col in ["K_eff", "assocmax_gcimp", "assocmax_methylation_status"]:
            delta = u.loc[good, col] - t.loc[good, col]
            changes.append(
                dict(
                    setting=setting,
                    metric=col,
                    n=len(delta),
                    mean_change=delta.mean(),
                    min_change=delta.min(),
                    max_change=delta.max(),
                )
            )
    publish(
        "sensitivity",
        dict(by_seed=table, settings=sensitivity_rows(table), paired_vs_K30=changes),
        dict(
            qualified=table.groupby("setting").qualified.sum().astype(int).to_dict(),
            source_sha=c.src,
            total=len(table),
            unresolved=int((~table.qualified.astype(bool)).sum()),
        ),
    )
    print("Saved GBM D.3 aggregate results", flush=True)


def main(c):
    import lifelines
    import scipy
    import sklearn
    from lifelines.statistics import logrank_test
    from studies.gbm.controlled.clinical import mixture, survival_data

    times, events, used, _ = survival_data(c.ann)
    logrank_checks = []
    recs = manifest()
    ref, fits = reference(c, recs)
    scores = []
    assocs = []
    surv = []
    all_cuts = []
    hist = []
    medoids = []
    for m in METHODS:
        normals = []
        for s in range(25):
            rec = recs[m, s]
            d = fits[s] if m == "cling" else fit(c, rec)
            row, a = score(c, rec, d, True)
            scores.append(row)
            assocs.append(a)
            if m == "cling":
                hist.extend(traces(rec, d))
            all_cuts.extend(thresholds(c, d, m, s))
            z = d["z"]
            surv.append(dict(method=m, seed=s, **clinical(z, c.ann, row["axis_factor"], s)))
            x = z[used, row["axis_factor"] - 1]
            group, high = mixture(x, s)
            for label, y in (("mixture", group if high else ~group), ("median", x > np.median(x))):
                pp = [
                    logrank_test(
                        times[a], times[~a], event_observed_A=events[a], event_observed_B=events[~a]
                    ).p_value
                    for a in (y, ~y)
                ]
                cur = surv[-1]["gcimp_factor_" + label + "_p"]
                check(np.all(np.abs(np.asarray(pp) - cur) < 1e-10), "Log-rank cross-check failed")
                logrank_checks.append(
                    dict(
                        method=m,
                        seed=s,
                        split=label,
                        p_corrected=cur,
                        p_lifelines=pp[0],
                        p_reversed=pp[1],
                    )
                )
            normals.append((z - z.mean(0)) / (z.std(0) + 1e-9))
        sim = np.zeros((25, 25))
        for i, j in itertools.combinations(range(25), 2):
            cor = abs(normals[i].T @ normals[j]) / N
            sim[i, j] = sim[j, i] = cor[linear_sum_assignment(-cor)].mean()
        medoids.extend(
            dict(method=m, seed=i, mean_assignment=val, medoid=i == int(sim.sum(1).argmax()))
            for i, val in enumerate(sim.sum(1) / 24)
        )
        print("Validated 25 fits", m, flush=True)
    tbl = pd.DataFrame(scores)
    cut = pd.DataFrame(all_cuts)
    sv = pd.DataFrame(surv)
    included = tbl[tbl.method == "cling"]
    check(len(tbl) == 125 and len(cut) == 750 and len(sv) == 125, "Incomplete GBM evidence")
    cutoff = (
        cut.groupby(["method", "threshold"])
        .agg(
            n=("seed", "size"),
            mean_retained=("K_kept", "mean"),
            sd_retained=("K_kept", "std"),
            varying_mean=("n_varying", "mean"),
            mean_max_gcimp=("max_gcimp", "mean"),
            mean_max_methylation=("max_methylation", "mean"),
            n_second_detected=("second_detected", "sum"),
            n_fallback=("fallback", "sum"),
        )
        .reset_index()
    )
    check(
        np.array_equal(cut[cut.threshold.eq(0.01)].K_kept, tbl.K_eff), "Incorrect cutoff assignment"
    )
    extra, h = representative(c, fits, ref)
    paired = tbl.pivot(index="seed", columns="method", values="fit_seconds")
    ratios = paired.div(paired.cling, axis=0)
    cost = []
    for m in METHODS:
        vals = ratios[m]
        cost.append(
            dict(
                method=m,
                ratio_of_means=paired[m].mean() / paired.cling.mean(),
                paired_median=vals.median(),
                paired_q25=vals.quantile(0.25),
                paired_q75=vals.quantile(0.75),
                cling_faster=int((vals > 1).sum()),
            )
        )
    t = summaries(tbl)
    table3 = t[t.metric.str.startswith("assocmax_")]
    c10 = t[t.metric.str.startswith(("decode_balacc_", "non_gcimp_"))]
    c11 = t[
        t.metric.isin(
            [
                "K_eff",
                "var_expr",
                "var_meth",
                "max_tss_assoc",
                "n_batch_flagged",
                "factor_factor_maxcorr",
                "fit_seconds",
                "peak_mib",
            ]
        )
    ]
    c12 = tests(tbl)
    c15 = survival_summary(sv)
    other = sv[sv.method.isin(("pca", "muvi", "mofa"))]
    h.update(
        reference_seed=ref,
        reference_K=len(fits[ref]["idx"]),
        reference_elbo=fits[ref]["elbo"],
        n_primary=len(tbl),
        qualified=int(included.qualified.sum()),
        inspection="maximum ELBO",
        source_sha=c.src,
        platform=c.details,
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        lifelines=lifelines.__version__,
        under_1_5GiB_every_fit=bool(tbl.peak_mib.max() < 1536),
        under_1_5GiB_all_means=bool(tbl.groupby("method").peak_mib.mean().max() < 1536),
        other_hr_age_range=[other.minority_arm_hr_age.min(), other.minority_arm_hr_age.max()],
        other_agreement_range=[
            other.gcimp_factor_mixture_vs_gcimp_accuracy.min(),
            other.gcimp_factor_mixture_vs_gcimp_accuracy.max(),
        ],
        median_concordance_range=[c15.gcimp_factor_c_factor.min(), c15.gcimp_factor_c_factor.max()],
        mask_disagreements=int((~tbl.raw_vs_recomputed_mask).sum()),
        maximum_per_factor_r2_error=float(tbl.max_r2_error.max()),
        permutations="Only representative GSEA, computed by hallmark.py",
    )
    save("supplemental/logrank.csv", logrank_checks)
    publish(
        "primary",
        dict(
            by_seed=tbl,
            all_associations=pd.concat(assocs, ignore_index=True),
            summary_stats=t,
            table_3=table3,
            table_C10=c10,
            table_C11=c11,
            table_C12=c12,
            table_C15=c15,
            survival=sv,
            thresholds_by_seed=cut,
            thresholds=cutoff,
            figure_4=figures4(tbl),
            sofa_equivalence=tost(tbl),
            convergence=hist,
            medoids=medoids,
            runtime=cost,
            **extra,
        ),
        h,
    )
    print(
        "Saved primary summaries, reference",
        ref,
        "axis",
        h["gcimp_factor"],
        "second",
        h["second_factor"],
        "mask discrepancies",
        h["mask_disagreements"],
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    warnings.simplefilter("error", ConvergenceWarning)
    check(
        len(sys.argv) == 2 and sys.argv[1] in ("primary", "sensitivity"),
        "Pass primary or sensitivity",
    )
    with threadpool_limits(1):
        (main if sys.argv[1] == "primary" else sensitivity)(Cohort())
