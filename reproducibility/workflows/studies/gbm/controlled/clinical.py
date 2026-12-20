"""GBM clinical endpoints for the two different G-CIMP mixture populations."""

import numpy as np
import pandas as pd
from benchmarks.real_gbm.gbm_logrank import logrank2
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from studies.gbm.controlled.paths import require as check


def survival_data(ann):
    t = pd.to_numeric(ann.OS_MONTHS, errors="coerce").to_numpy(float)
    stat = ann.OS_STATUS.astype(str).str.upper()
    e = (stat.str.contains("DECEAS") | stat.str.startswith("1")).to_numpy().astype(int)
    ok = np.isfinite(t) & (t >= 0) & ann.OS_STATUS.notna().to_numpy()
    age = pd.to_numeric(ann.AGE, errors="coerce").to_numpy(float)
    check(ok.sum() == 276 and e[ok].sum() == 223, "Follow-up cohort differs")
    return t[ok], e[ok], ok, age


def indicator(ann):
    v = ann.gcimp.str.strip().str.casefold()
    return v.map({"g-cimp": 1.0, "non-g-cimp": 0.0}).to_numpy(dtype=float)


def logrank(t, e, g):
    _, p = logrank2(t, e, g)
    check(np.isfinite(p), "Degenerate log-rank split")
    return p


def concordance(t, e, x):
    ok = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    c = ((x[:, None] > x[None, :]) & ok).sum() + 0.5 * ((x[:, None] == x[None, :]) & ok).sum()
    c = float(c / ok.sum())
    return max(c, 1 - c)


def cox(t, e, x, prefix, **control):
    from lifelines import CoxPHFitter

    data = pd.DataFrame(dict(T=t, E=e, x=np.asarray(x, float), **control)).dropna()
    row = CoxPHFitter().fit(data, "T", "E").summary.loc["x"]
    values = [row[k] for k in ("exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p")]
    check(np.isfinite(values).all(), "Invalid Cox estimate")
    return dict(zip([prefix + k for k in ("", "_low", "_high", "_p", "_n")], values + [len(data)]))


def mixture(x, seed):
    xx = x[:, None]
    gm = GaussianMixture(n_components=2, random_state=seed).fit(xx)
    check(gm.converged_, "Mixture did not converge")
    group = gm.predict(xx)
    n = np.bincount(group, minlength=2)
    check(min(n) > 0, "Empty mixture group")
    return group == int(n.argmin()), bool(np.argmin(n) == np.argmax(gm.means_.ravel()))


def standardized(x):
    return (x - x.mean()) / (x.std() + 1.0e-12)


def clinical(z, ann, axis, seed):
    t, e, ok, age = survival_data(ann)
    gc = indicator(ann)
    lab = np.isfinite(gc)
    check(lab.sum() == 275, "Missing G-CIMP cases")
    x = z[:, axis - 1]
    a, upper = mixture(x, seed)
    b, high = mixture(x[ok], seed)
    acc = float(np.mean(a[lab] == gc[lab]))
    joined = lab & ok
    binary = np.asarray(gc[joined], int)
    sign = 1.0 if np.corrcoef(x[lab], gc[lab])[0, 1] >= 0 else -1.0
    zz = sign * standardized(x[ok])
    pm = logrank(t, e, b if high else ~b)
    md = logrank(t, e, x[ok] > np.median(x[ok]))
    out = dict(
        gcimp_factor=axis,
        n_all=len(x),
        labelled=int(lab.sum()),
        all_minority_n=int(a.sum()),
        all_minority_high=upper,
        gcimp_factor_mixture_vs_gcimp_accuracy=max(acc, 1 - acc),
        n_followup=len(t),
        events=int(e.sum()),
        gcimp_factor_minority_n=int(b.sum()),
        minority_events=int(e[b].sum()),
        mixture_refit_disagreements=int(np.sum(a[ok] != b)),
        n_labelled_survival=int(joined.sum()),
        minority_label_mismatches=int(np.sum(b[lab[ok]] != binary)),
        gcimp_factor_mixture_p=pm,
        gcimp_factor_median_p=md,
        gcimp_factor_c_factor=concordance(t, e, x[ok]),
        gcimp_factor_c_split=concordance(t, e, b.astype(float)),
        score_sign_to_gcimp=sign,
    )
    for var, keys in (
        (b, ("minority_arm_hr", "minority_arm_hr_age")),
        (zz, ("per_sd_hr_gcimp_direction", "per_sd_hr_age")),
    ):
        out.update(cox(t, e, var, keys[0]))
        out.update(cox(t, e, var, keys[1], age=age[ok]))
    return out


def age_table(z, ann):
    _, _, _, age = survival_data(ann)
    label = indicator(ann)
    ok = np.isfinite(age)
    both = ok & np.isfinite(label)
    check((ok.sum(), both.sum()) == (277, 275), "Age cohort differs")
    ctrl = label[both]
    mat = np.column_stack([np.ones(len(ctrl)), stats.rankdata(ctrl)])

    def residual(x):
        y = stats.rankdata(x)
        return y - mat @ np.linalg.lstsq(mat, y, rcond=None)[0]

    rows = []
    for i, x in enumerate(z.T):
        rho = stats.spearmanr(age[ok], x[ok]).statistic
        common = stats.spearmanr(age[both], x[both]).statistic
        partial = np.corrcoef(residual(age[both]), residual(x[both]))[0, 1]
        r = np.corrcoef(np.stack([stats.rankdata(col) for col in (age[both], x[both], ctrl)]))
        check(
            abs(
                partial
                - (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
            )
            < 1e-10,
            "Partial correlation verification failed",
        )
        r2 = np.corrcoef(stats.rankdata(age[ok]), x[ok])[0, 1] ** 2
        rows.append(
            dict(
                factor=i + 1,
                n_age=ok.sum(),
                n_complete=both.sum(),
                spearman_all=rho,
                spearman_complete=common,
                partial_spearman=partial,
                ranked_age_score_adj_R2=max(0.0, 1 - (1 - r2) * (ok.sum() - 1) / (ok.sum() - 2)),
            )
        )
    return pd.DataFrame(rows)


def representative_clinical(z, ann, axis, second, seed):
    t, e, ok, age = survival_data(ann)
    gc = indicator(ann)
    valid = np.isfinite(gc[ok])
    out = cox(t[valid], e[valid], gc[ok][valid], "label_hr_age", age=age[ok][valid])
    if second is not None:
        out.update(
            cox(
                t,
                e,
                standardized(z[ok, second - 1]),
                "second_hr_age_axis",
                age=age[ok],
                axis=standardized(z[ok, axis - 1]),
            )
        )
    call = ann.idh1.astype(str).str.upper()
    mut = call.str.contains(r"R\d", regex=True, na=False).to_numpy()
    wt = call.isin(["WT", "WILDTYPE", "WILD-TYPE", "WILD TYPE", "0", "NORMAL"]).to_numpy()
    lab = wt | mut
    check((lab.sum(), (~lab).sum()) == (232, 46), "IDH1 labels differ")
    y = np.where(mut[lab], "MUT", "WT")
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    ba = cross_val_score(clf, z[lab], y, cv=cv, scoring="balanced_accuracy", error_score="raise")
    clf.fit(z[lab], y)
    pred = clf.predict(z[~lab])
    out.update(
        idh1_cv_balanced_accuracy=float(ba.mean()),
        idh1_cv_sd=float(ba.std(ddof=1)),
        idh1_labelled=int(lab.sum()),
        idh1_missing=len(pred),
        idh1_mutant_predictions=int((pred == "MUT").sum()),
        idh1_wildtype_predictions=int((pred == "WT").sum()),
    )
    # Summaries only. Curves and scores with patient-level event times stay on cluster.
    small, _ = mixture(z[ok, axis - 1], seed)
    for group, mask in [("minority", small), ("remaining", ~small)]:
        for month in range(0, 121, 12):
            out[f"{group}_risk_{month}"] = int(np.sum(mask & (t >= month)))
    return out
