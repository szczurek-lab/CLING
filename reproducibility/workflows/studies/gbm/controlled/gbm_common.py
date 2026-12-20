"""Shared checks for the 278-patient GBM analysis. Inputs stay on the HPC."""

import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from studies.gbm.controlled import paths
from studies.gbm.controlled.paths import (
    FEATURES as D,
    HERE,
    SETTINGS,
    VIEWS,
    WF,
    N,
    sha,
    PANEL as METHODS,
    require as check,
)

ROOT = paths.experiment()
DATA = paths.data_dir()
OUT = ROOT / "gbm/check"
LABELS = ("transcriptional_subtype", "methylation_status", "gcimp", "mgmt")
TARGETS = (3, 6, 8, 12, 13, 16, 20, 24, 27)


def save(file, content):
    """Atomic and idempotent output. Never replace different prior evidence."""
    f = OUT / file
    f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if isinstance(content, list):
        content = pd.DataFrame(content)
    if isinstance(content, pd.DataFrame):
        data = content.to_csv(index=False, lineterminator="\n")
    else:
        data = (
            json.dumps(
                content, allow_nan=False, sort_keys=True, indent=2, default=lambda x: x.item()
            )
            + "\n"
        )
    blob = data.encode()
    with tempfile.NamedTemporaryFile(dir=f.parent) as tmp:
        tmp.write(blob)
        tmp.flush()
        try:
            os.link(tmp.name, f)
        except FileExistsError:
            check(f.read_bytes() == blob, "Different existing result for " + file)
    return hashlib.sha256(blob).hexdigest()


def publish(group, tables, meta):
    files = {f"{group}/{key}.csv": save(f"{group}/{key}.csv", df) for key, df in tables.items()}
    meta.update(
        files=files,
        scripts={
            k: sha(HERE / k) for k in ("gbm_common.py", "clinical.py", "evaluate.py", "hallmark.py")
        },
        versions=dict(numpy=np.__version__, pandas=pd.__version__, python=sys.version.split()[0]),
    )
    save(f"{group}/summary.json", meta)


def sourcefiles():
    sys.path[:0] = [str(WF / "benchmarks/real_gbm"), str(WF / "analysis")]
    import factor_figure_common
    import gbm_residual_classes
    import gbm_retained_thresholds
    import scoring

    for module in (scoring, factor_figure_common, gbm_residual_classes, gbm_retained_thresholds):
        check(
            Path(module.__file__).resolve().is_relative_to(WF.resolve()),
            "Unexpected scoring dependency",
        )
    return scoring, factor_figure_common, gbm_residual_classes, gbm_retained_thresholds


def manifest(setting="gbm"):
    src = ROOT / setting / "manifest.csv"
    with src.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        meth = row["method"]
        s = int(row["seed"])
        p = (src.parent / row["embedding"]).resolve()
        check(
            (meth, s) not in out and p.is_relative_to(ROOT.resolve()),
            "Duplicate seed or external file",
        )
        digest = sha(p)
        check(row["embedding_sha"] == digest, "Stale embedding")
        rec = src.parent / "runs" / str(s) / (row["method"] + ".json")
        info = json.loads(rec.read_text())
        check(int(info["seed"]) == s and info["embedding_sha"] == digest, "Stale fit metadata")
        sov = info.get("solver", {})
        check(
            info.get("method") == meth
            and info.get("setting") == setting
            and info.get("views") == list(VIEWS),
            "Fit provenance, setting or view order differs",
        )
        if meth == "cling":
            check(
                (info.get("initial_K"), info.get("prior_shape"), info.get("prior_rate"))
                == SETTINGS[setting]
                and info.get("nobs") == 2 * N * D,
                "Unexpected CLING configuration",
            )
            reason = sov.get("reason") or row.get("reason")
            steps = sov.get("n_iterations") or row.get("sweeps")
            check(reason and steps, "Missing CLING qualification status")
            passed = (
                reason != "cap"
                and info.get("passed", True)
                and int(sov.get("quick", steps) or -1) == int(steps)
            )
            if sov.get("log"):
                check(
                    sov["log"][-1][0] == int(steps) and sov["log"][-1][1] == sov["final_elbo"],
                    "Stop and ELBO do not match trace",
                )
            check(passed, "Unresolved CLING fit, do not report as converged")
        else:
            passed = reason = steps = None
        fit = float(row["fit_seconds"])
        mem = float(row["peak_mib"])
        check(fit > 0 and mem > 0 and np.isfinite(fit + mem), "Missing resource measurement")
        out[meth, s] = dict(
            p=p,
            sha=digest,
            seed=s,
            method=meth,
            setting=setting,
            solver=sov,
            qualified=passed,
            reason=reason,
            steps=steps,
            fit_seconds=fit,
            peak_mib=mem,
            node=row.get("node", ""),
            position=row.get("position", ""),
        )
    expected = {
        (m, s)
        for m in (METHODS if setting == "gbm" else ["cling"])
        for s in range(25 if setting == "gbm" else 10)
    }
    check(
        set(out) == expected and len({r["p"] for r in out.values()}) == len(expected),
        "Manifest coverage " + setting,
    )
    return out


class Cohort:
    def __init__(self):
        self.score, self.fig, self.residual, self.threshold = sourcefiles()
        self.x = {}
        self.features = {}
        self.src = {}
        for view in VIEWS:
            p = DATA / f"view_{view}.tsv"
            self.src[p.name] = sha(p)
            t = pd.read_csv(p, sep="\t", index_col=0)
            check(t.index.is_unique and t.shape[1] == D, "View input format")
            self.x[view] = t
            self.features[view] = t.columns.to_numpy(dtype=str)
        common = self.x["expression"].index.intersection(self.x["methylation"].index, sort=False)
        self.ids = common.to_numpy(dtype=str)
        check(len(self.ids) == N, "Unexpected cohort size")
        for view in VIEWS:
            x = self.x[view].loc[common].to_numpy(dtype=float)
            check(np.isfinite(x).all(), "Missing processed feature")
            self.x[view] = x - x.mean(0)
        for file in ("covariates.tsv", "labels.tsv"):
            self.src[file] = sha(DATA / file)
        self.ann = self.score.load_annotations(DATA, self.ids)
        check(
            len(self.ann) == N and np.array_equal(self.ann.index.astype(str), self.ids),
            "Annotation join",
        )
        check(
            self.ann.gcimp.notna().sum() == 275 and self.ann.AGE.notna().sum() == 277,
            "Incorrect clinical annotation",
        )
        eligible = (
            self.ann.gcimp.str.strip().str.casefold().eq("non-g-cimp")
            & self.ann.methylation_status.notna()
            & ~self.ann.methylation_status.str.strip().str.casefold().eq("g-cimp")
        )
        self.use = eligible.to_numpy(dtype=bool)
        self.target = self.ann.methylation_status[eligible].to_numpy(dtype=str)
        check(self.use.sum() == 250 and len(set(self.target)) == 5, "Non-G-CIMP cohort")
        check(
            sorted(pd.Series(self.target).value_counts().tolist()) == [29, 38, 38, 69, 76],
            "Non-G-CIMP classes disagree",
        )
        from sklearn.model_selection import StratifiedKFold

        self.splits = list(
            StratifiedKFold(5, shuffle=True, random_state=20261127).split(self.target, self.target)
        )
        self.details = {}
        if (DATA / "manifest.json").exists():
            doc = json.loads((DATA / "manifest.json").read_text())
            self.details = {k: doc.get(k) for k in ("expr_platform", "meth_platform")}
            self.src["manifest.json"] = sha(DATA / "manifest.json")
        check(
            self.details == dict(expr_platform="affymetrix", meth_platform="hm27"),
            "Expected the Affymetrix and HM27 cohort",
        )
        paths.verify_inputs(self.src)


def unit(w, center=False):
    x = w - w.mean(0) if center else w
    den = np.linalg.norm(x, axis=0)
    return np.divide(x, den, out=np.zeros_like(x), where=den > 0)


def keep_at(r, cut):
    keep = r.max(1) >= cut if cut else np.ones(len(r), dtype=bool)
    if not keep.any():
        keep[int(r.max(1).argmax())] = True
    return np.flatnonzero(keep)


def fit(c, rec):
    p = rec["p"]
    with np.load(p, allow_pickle=False) as t:
        check(np.array_equal(c.ids, t["samples"].astype(str)), "Unexpected patient order")
        full = t["Z_full"].astype(float)
        z = t["Z"].astype(float)
        idx = t["kept"]
        r = t["r2"].astype(float)
        w = [t["W_full_" + v].astype(float) for v in VIEWS]
        for v in VIEWS:
            if "feature_names_" + v in t:
                check(
                    np.array_equal(t["feature_names_" + v].astype(str), c.features[v]),
                    "Feature order",
                )
        pre = t["var_expl_per_view_full"].astype(float)
        post = t["var_expl_per_view"].astype(float)
        adapter = t["adapter_var_view"].astype(float) if "adapter_var_view" in t else pre
        elbo = float(t["final_elbo"]) if "final_elbo" in t else rec["solver"].get("final_elbo")
    k = SETTINGS[rec["setting"]][0]
    check(
        full.shape == (N, k) and r.shape == (k, 2) and all(a.shape == (D, k) for a in w),
        "Unexpected unpruned model dimensions",
    )
    check(
        np.array_equal(keep_at(r, 0.01), idx) and np.array_equal(full[:, idx], z),
        "Retention mismatch",
    )
    check(
        all(np.isfinite(y).all() for y in [full, r, z] + w) and (z.std(0) > 0).all(),
        "Nonfinite fit",
    )
    if rec["method"] == "cling":
        check(
            elbo is not None
            and np.isfinite(elbo)
            and rec["solver"].get("final_elbo", elbo) == elbo,
            "Missing or inconsistent final ELBO",
        )
    return dict(z=z, full=full, r=r, idx=idx, w=w, elbo=elbo, pre=pre, post=post, adapter=adapter)


def reconstruction(c, d):
    """Use complete centered views. Single-factor and conditional scores are distinct."""
    z, idx = d["full"], d["idx"]
    a, b = [], []
    out = {}
    for j, key in enumerate(("expr", "meth")):
        x = c.x[VIEWS[j]]
        w = d["w"][j]
        ss = np.sum(x * x)
        cross = z.T @ x
        energy = np.sum(z * z, axis=0) * np.sum(w * w, axis=0)
        single = (2 * np.sum(cross * w.T, axis=1) - energy) / ss
        err = x - z @ w.T
        conditional = (2 * np.sum((z.T @ err) * w.T, axis=1) + energy) / ss
        a.append(single)
        b.append(conditional)
        out["var_" + key] = 1.0 - np.sum(err**2) / ss
        out["var_retained_" + key] = 1.0 - np.sum((x - z[:, idx] @ w[:, idx].T) ** 2) / ss
        ix = int(idx[0])
        check(
            abs(single[ix] - (1.0 - np.sum((x - np.outer(z[:, ix], w[:, ix])) ** 2) / ss)) < 1e-10,
            "Direct rank-one variance check",
        )
    a, b = np.column_stack(a), np.column_stack(b)
    r = d["r"]
    out.update(
        var_expl_total=0.5 * (out["var_expr"] + out["var_meth"]),
        max_r2_error=float(np.max(abs(np.clip(a, 0, 1) - np.clip(r, 0, 1)))),
        max_conditional_gap=float(np.max(abs(np.clip(b, 0, 1) - np.clip(r, 0, 1)))),
        raw_vs_recomputed_mask=bool(np.array_equal(idx, keep_at(a, 0.01))),
    )
    pre = np.array([out["var_expr"], out["var_meth"]])
    post = np.array([out["var_retained_expr"], out["var_retained_meth"]])
    check(
        np.max(abs(pre - d["pre"])) < 1e-8 and np.max(abs(post - d["post"])) < 1e-8,
        "Processed matrix and native weight reconstruction disagree",
    )
    out["adapter_max_delta"] = float(np.max(abs(d["adapter"] - pre)))
    out["adapter_var_expr"], out["adapter_var_meth"] = d["adapter"]
    return out


def reference(c, rows):
    fits = {s: fit(c, rows["cling", s]) for s in range(25)}
    ref = max(fits, key=lambda s: fits[s]["elbo"])
    check(
        (ref, fits[ref]["z"].shape[1]) == (6, 27),
        "New representative or retention count, check factor references before publication",
    )
    return ref, fits
