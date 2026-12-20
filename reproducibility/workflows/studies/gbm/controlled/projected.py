"""Patient-disjoint GBM threshold analysis using *frozen* CLING loadings only."""

import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from studies.gbm.controlled.paths import require as check
from studies.gbm.controlled.paths import sha
from studies.gbm.controlled.retention_core import (
    CUTS,
    eta2,
    keep_indices,
    put,
    read,
    separate_r2,
)

SECTIONS = {"train": 194, "validation": 42, "test": 42, "platform_test": 80}
TESTS = {"test": "HM27", "platform_test": "HM450"}
VIEWS = ("expression", "methylation")
PRIOR = ("primary", "default_alpha", "strong_delta", "default_alpha_strong_delta")
FIELDS = {
    "G_CIMP_METHYLATION": (42, 78),
    "METHYLATION_STATUS": (42, 72),
    "SECONDARY_METHYLATION": (39, 68),
    "MGMT_STATUS": (42, 71),
    "EXPRESSION_SUBTYPE": (42, 78),
}
RAW = dict(
    expression="c440443fae208a02d712ba875e952965aafde226c67f78e64950df2236e6add4",
    hm27="cd97955e1561114bba94846a0d146ff63a77b5f845df06e4fc81ec3d03b3b99b",
    hm450="72390e19c70d5def180b2c0ec186d7ed2ae79e6d6cd9b39079c4891a6957dde2",
)
BRENNAN = "bae781e3a27e54f2c1d2f458eee292c9a3b3d11d2fb3d42808150e18b008a196"


def split_ok(splits):
    check({s: len(a) for s, a in splits.items()} == SECTIONS, "unexpected validation split sizes")
    rows = sum((splits[s] for s in SECTIONS), [])
    check(
        len({x[:12] for x in rows}) == len(rows) and all(x[13:15] == "01" for x in rows),
        "platform overlap, duplicate or non-primary sample",
    )
    ordered = sorted(
        rows[:278], key=lambda s: hashlib.sha256(("CLING2-1701|" + s[:12]).encode()).digest()
    )
    check(
        rows[:278] == ordered and sorted(rows[278:]) == rows[278:],
        "split order differs from locked rule",
    )


def collect(work):
    split = read(work / "splits.json")
    split_ok(split)
    meta = read(work / "manifest.json")
    check(
        meta["sizes"] == SECTIONS and meta["inputs"] == RAW,
        "validation manifest provenance differs",
    )
    arrays = {}
    for section, n in SECTIONS.items():
        with np.load(work / (section + ".npz"), allow_pickle=False) as src:
            y = np.hstack([src[v] for v in VIEWS])
            obs = np.hstack([src[v + "_available"] for v in VIEWS])
        check(
            y.shape == obs.shape == (n, 10000) and obs.dtype == bool and np.isfinite(y).all(),
            "invalid standardized validation cohort",
        )
        for j, v in enumerate(VIEWS):
            prop = float(obs[:, j * 5000 : (j + 1) * 5000].mean())
            check(
                abs(prop - meta["missingness"][section + "/" + v]["valid_entries_fraction"])
                < 1e-10,
                "missing features disagree with manifest",
            )
        arrays[section] = (y, obs)
    x = arrays["train"][0]
    check(
        np.max(np.abs(x.mean(0))) < 1e-8 and np.max(np.abs(x.std(0, ddof=1) - 1)) < 1e-8,
        "training matrix not standardized by training sample SD",
    )
    withheld = []
    with np.load(work / "preprocessing.npz", allow_pickle=False) as params:
        for j, v in enumerate(VIEWS):
            ii = params[v + "_score_mask"]
            expected = np.random.default_rng(1701 + j).permutation(5000)[:500]
            check(np.array_equal(ii, expected), "validation-feature selection mismatch")
            withheld.append(5000 * j + ii)
            # Missing inputs used during fitting are imputed using training medians.
            median = (params[v + "_median"] - params[v + "_mean"]) / params[v + "_sd"]
            window = slice(5000 * j, 5000 * j + 5000)
            for y, obs in arrays.values():
                err = np.where(obs[:, window], 0.0, y[:, window] - median)
                check(np.max(np.abs(err)) < 1e-9, "imputed values disagree with training medians")
    return split, arrays, withheld


def project(y, mask, weights):
    """OLS using observed features only. Group by bit-packed missingness pattern."""
    check(
        y.shape == mask.shape and y.shape[1] == weights.shape[0] and mask.dtype == bool,
        "invalid projection dimensions",
    )
    z = np.empty((len(y), weights.shape[1]))
    groups = {}
    for k, row in enumerate(np.packbits(mask, axis=1)):
        groups.setdefault(row.tobytes(), []).append(k)
    for indices in groups.values():
        avail = mask[indices[0]]
        check(avail.any(), "empty projection mask")
        x = weights[avail]
        rhs = y[np.ix_(indices, avail)].T
        coef = np.linalg.lstsq(x, rhs, rcond=1e-8)[0]
        z[indices] = coef.T
    check(np.isfinite(z).all(), "non-finite scores for projection")
    return z


def validation_loss(inputs, withheld, w):
    y, present = inputs
    mask = present.copy()
    mask[:, np.concatenate(withheld)] = False
    z = project(y, mask, w)
    losses = []
    for ix in withheld:
        diff = (y[:, ix] - z @ w[ix].T)[present[:, ix]]
        check(diff.size > 0, "no testable validation entries")
        losses.append(float(np.mean(diff**2)))
    return losses


def native(train, src, weights, strength, expected_keep):
    """Reconstruct masked scores from one native fit. The training fit used imputed inputs."""
    with np.load(src, allow_pickle=False) as x:
        w, s = x["w"], x["strength"]
        z = x["Z_full"] if "Z_full" in x else None
        r = x["r2"] if "r2" in x else None
    check(
        s.shape == strength.shape
        and np.isfinite(w).all()
        and w.shape == (10000, len(s))
        and np.allclose(strength, s, rtol=1e-8, atol=1e-10)
        and np.allclose(weights, w[:, expected_keep], rtol=1e-8, atol=1e-10),
        "unpruned loadings do not reproduce the selected fit",
    )
    gap = None
    if z is not None:
        check(
            z.shape == (len(train), len(s)) and np.isfinite(z).all(),
            "invalid native training factors",
        )
        per = []
        for x, v in zip(np.hsplit(train, 2), np.vsplit(w, 2)):
            per.append(separate_r2(x, np.ones_like(x, dtype=bool), float(np.sum(x * x)), z, v))
        direct = np.column_stack(per)
        gap = float(np.max(np.abs(direct.max(1) - np.clip(s, 0.0, 1.0))))
        check(gap < 1e-9, "training single-factor strengths disagree with direct residuals")
        if r is not None:
            check(
                r.shape == direct.shape and np.max(np.abs(direct - np.clip(r, 0.0, 1.0))) < 1e-9,
                "training per-view factor strengths disagree with direct residuals",
            )
        for cut in CUTS:
            check(
                np.array_equal(keep_indices(direct.max(1), cut)[0], keep_indices(s, cut)[0]),
                "native training cutoffs differ from direct residuals",
            )
    return w, s, gap


def lock(work, arrays, withheld):
    rows = []
    full = {}
    for rank in (15, 30):
        for prior in PRIOR:
            stem = "cling-" + str(rank) + ("" if prior == "primary" else "-" + prior)
            base = work / (stem + ".npz")
            meta = read(work / (stem + ".json"))
            with np.load(base, allow_pickle=False) as fit:
                w, keep, s = fit["w"], fit["keep"], fit["strength"]
            idx, fallback = keep_indices(s, 0.01)
            check(
                meta["method"] == "cling"
                and meta["converged"]
                and meta["seed"] == 1701
                and meta["requested_K"] == rank
                and meta["retained_K"] == len(idx)
                and keep.dtype == bool
                and keep.shape == s.shape == (rank,)
                and np.array_equal(np.flatnonzero(keep), idx)
                and w.shape == (10000, len(idx))
                and np.isfinite(w).all(),
                "training fit or mask does not match configuration",
            )
            loss = validation_loss(arrays["validation"], withheld, w)
            gap = abs(np.mean(loss) - meta["validation_MSE"])
            check(gap < 1e-8, "independent masked validation loss mismatch")
            raw = work / (stem + "-unpruned.npz")
            dev = None
            if prior == "primary" or raw.exists():
                ww, strength, dev = native(arrays["train"][0], raw, w, s, idx)
                if prior == "primary":
                    full[rank] = (ww, strength)
            rows.append(
                dict(
                    stem=stem,
                    prior=prior,
                    rank=rank,
                    K=len(idx),
                    fallback=fallback,
                    mse_expression=loss[0],
                    mse_methylation=loss[1],
                    validation_mse=float(np.mean(loss)),
                    mse_abs_error=float(gap),
                    r2_abs_error=dev,
                    fit_sha256=sha(base),
                    raw_sha256=sha(raw) if raw.exists() else None,
                    converged=meta.get("converged"),
                    sweeps=meta.get("sweeps"),
                )
            )
    key = lambda r: (r["validation_mse"], r["rank"], r["stem"])
    primary = min((r for r in rows if r["prior"] == "primary"), key=key)
    alternative = min(rows, key=key)
    return rows, primary, alternative, full[primary["rank"]]


def molecular(z, labels, splits, axes):
    rows = []
    for field in FIELDS:
        y = labels["METHYLATION_STATUS" if field == "SECONDARY_METHYLATION" else field]
        if field == "SECONDARY_METHYLATION":
            y = y.where(y != "G-CIMP")
        train = y.reindex(splits["train"])
        good = train.notna().to_numpy()
        x = z["train"][good]
        observed = train[good].to_numpy(dtype=str)
        train_r, _, valid = eta2(observed, x)
        k = int(np.argmax(train_r))
        check(valid[k], "selected training axis is constant")
        for which, cols in (("one", np.array([k])), ("all", np.arange(x.shape[1]))):
            model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=ConvergenceWarning)
                model.fit(x[:, cols], observed)
            for q, section in enumerate(TESTS):
                test = y.reindex(splits[section])
                good = test.notna().to_numpy()
                truth = test[good].to_numpy(dtype=str)
                check(
                    len(truth) == FIELDS[field][q], "unexpected held-out molecular endpoint count"
                )
                subset = z[section][good]
                pred = model.predict(subset[:, cols])
                groups, counts = np.unique(truth, return_counts=True)
                f1 = f1_score(truth, pred, labels=groups, average="macro", zero_division=0)
                raw, adj, valid = eta2(truth, subset[:, [k]])
                check(bool(valid[0]), "frozen projection constant in a test cohort")
                rows.append(
                    dict(
                        method="cling",
                        outcome=field,
                        section=section,
                        model=which,
                        n=len(truth),
                        factor=int(axes[k]) + 1,
                        train_eta2=float(train_r[k]),
                        frozen_axis_test_eta2=float(raw[0]) if which == "one" else None,
                        frozen_axis_test_adjusted_R2=float(adj[0]) if which == "one" else None,
                        macro_F1=float(f1),
                        class_counts=json.dumps(dict(zip(groups, counts.tolist())), sort_keys=True),
                    )
                )
    return rows


def primary_check(rows, summary):
    keys = ["outcome", "section", "model"]
    cols = [
        "n",
        "factor",
        "train_eta2",
        "frozen_axis_test_eta2",
        "frozen_axis_test_adjusted_R2",
        "macro_F1",
    ]
    candidate = rows[rows.threshold == 0.01].set_index(keys).sort_index()
    reference = summary[summary.method == "cling"].set_index(keys).sort_index()
    check(
        len(candidate) == 20
        and candidate.index.is_unique
        and candidate.index.equals(reference.index),
        "primary held-out outcome set mismatch",
    )
    x = candidate[cols].to_numpy(float)
    y = reference[cols].to_numpy(float)
    check(
        np.allclose(x, y, atol=1e-7, rtol=1e-6, equal_nan=True),
        "primary molecular scores differ from validation outcomes",
    )
    check(
        list(map(json.loads, candidate.class_counts))
        == list(map(json.loads, reference.class_counts)),
        "held-out class counts disagree",
    )
    return dict(zip(cols, np.nanmax(np.abs(x - y), axis=0).tolist()))


def table(rows, ranks):
    """One row per threshold. Keep both original back-referenced axis numbers and measured K."""
    summary = []
    for cut in CUTS:
        ref = ranks.loc[ranks.threshold == cut]
        check(len(ref) == 1, "missing or duplicated rank")
        record = dict(
            threshold=cut, selected=int(ref.selected.iloc[0]), usable=int(ref.usable.iloc[0])
        )
        for field, prefix, which in [
            ("G_CIMP_METHYLATION", "gcimp", "one"),
            ("SECONDARY_METHYLATION", "secondary", "one"),
            ("MGMT_STATUS", "mgmt", "all"),
        ]:
            view = rows[(rows.threshold == cut) & (rows.outcome == field) & (rows.model == which)]
            check(
                view.factor.nunique() == 1 and len(view) == 2,
                "missing endpoint or test-specific axis selection",
            )
            if which == "one":
                record[prefix + "_axis_1based"] = int(view.factor.iloc[0])
            metric = "frozen_axis_test_adjusted_R2" if which == "one" else "macro_F1"
            for section, platform in TESTS.items():
                record[prefix + "_" + platform + ("_adjR2" if which == "one" else "_F1")] = float(
                    view[view.section == section][metric].item()
                )
        summary.append(record)
    return summary


def evaluate(root, annotation):
    work = root / "validation/work"
    result = root / "validation/outcomes"
    out = root / "check/retention/validation"
    splits, arrays, withheld = collect(work)
    grid, primary, alternative, (w, s) = lock(work, arrays, withheld)
    put(out / "validation-grid.csv", grid)
    selected = read(result / "selected-ranks.json")
    check(
        selected["cling"] == primary["rank"]
        and selected["cling_validation_prior"] == alternative["stem"],
        "candidate rank selection disagrees with primary validation",
    )
    # No molecular labels entered in choosing either candidate. Use only the prespecified primary here.
    check(sha(annotation) == BRENNAN, "unexpected molecular annotation source")
    labels = pd.read_csv(annotation, sep="\t", comment="#", dtype=str).set_index("SAMPLE_ID")
    check(labels.index.is_unique, "repeated molecular annotation row")
    with np.load(work / (primary["stem"] + ".npz"), allow_pickle=False) as fit:
        stored = {section: fit[section] for section in SECTIONS}
    ranks = []
    rows = []
    errors = {}
    for cut in CUTS:
        selected, fallback = keep_indices(s, cut)
        weight = w[:, selected]
        raw = {
            section: project(*arrays[section], weight)
            for section in SECTIONS
            if section != "validation" or cut == 0.01
        }
        mu = raw["train"].mean(axis=0)
        sd = raw["train"].std(axis=0)
        active = sd >= 1e-8
        check(active.any(), "all training projections are constant")
        if cut == 0.01:
            check(active.all(), "primary projection contains a constant retained factor")
            for sec, b in raw.items():
                check(
                    stored[sec].shape == b.shape
                    and np.allclose(stored[sec], b, atol=1e-7, rtol=1e-6),
                    "primary projected coordinates disagree",
                )
                errors[sec] = float(np.max(np.abs(stored[sec] - b)))
        z = {sec: (b[:, active] - mu[active]) / sd[active] for sec, b in raw.items()}

        def listed(x):
            return " ".join(map(str, x + 1))

        ranks.append(
            dict(
                threshold=cut,
                selected=len(selected),
                usable=int(active.sum()),
                fallback=fallback,
                kept_1based=listed(selected),
                constant_train_axes=listed(selected[~active]),
            )
        )
        rows.extend(
            dict(threshold=cut, **r) for r in molecular(z, labels, splits, selected[active])
        )
    molecular_scores = pd.DataFrame(rows)
    gaps = primary_check(molecular_scores, pd.read_csv(result / "molecular-performance.csv"))
    tab = table(molecular_scores, pd.DataFrame(ranks))
    put(out / "threshold-ranks.csv", ranks)
    put(out / "threshold-molecular.csv", rows)
    put(out / "table-d17.csv", tab)
    metrics = [k for k in tab[0] if k.endswith("_adjR2")]
    report = dict(
        primary=primary["stem"],
        alternate=alternative["stem"],
        primary_converged=primary["converged"],
        sweep_count=primary["sweeps"],
        molecular_primary_errors=gaps,
        projection_abs_error=errors,
        identical_0_to_half_pct=all(
            {k: v for k, v in a.items() if k != "threshold"}
            == {k: v for k, v in ranks[0].items() if k != "threshold"}
            for a in ranks[1:3]
        ),
        maximum_absolute_adjR2_delta_all_vs_1pct=max(abs(tab[0][m] - tab[3][m]) for m in metrics),
        same_gcimp_at_1_and_2=(tab[3]["gcimp_axis_1based"] == tab[4]["gcimp_axis_1based"]),
        same_secondary_at_1_and_2=(
            tab[3]["secondary_axis_1based"] == tab[4]["secondary_axis_1based"]
        ),
        secondary_1pct_removed_at_5pct=(
            str(tab[3]["secondary_axis_1based"]) not in ranks[5]["kept_1based"].split()
        ),
        n_excluded_1pct=primary["rank"] - primary["K"],
        training_r2_directly_recomputed=primary["r2_abs_error"] is not None,
        views=list(VIEWS),
        sizes=SECTIONS,
        sklearn=sklearn.__version__,
        inputs={
            src.name: sha(src)
            for src in [
                work / "manifest.json",
                work / "splits.json",
                work / "preprocessing.npz",
                annotation,
                result / "selected-ranks.json",
                result / "molecular-performance.csv",
                *[work / (sec + ".npz") for sec in SECTIONS],
            ]
        },
    )
    put(out / "checks.json", report)
    print(
        primary["stem"],
        "validation,",
        report["n_excluded_1pct"],
        "excluded at 1%,",
        "max projection error",
        max(errors.values()),
    )
