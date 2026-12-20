"""Validate the rank and prior by masked reconstruction, then evaluate frozen scores."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from gbm_independent import RANKS


def select(work, methods):
    """Lock rank by outcome-blind entry validation. Break ties at smaller K."""
    choices, table = {}, []
    for method in methods:
        candidates = [json.loads((work/f"{method}-{k}.json").read_text()) for k in RANKS]
        choice = min(candidates, key=lambda x:(x["validation_MSE"],x["requested_K"]))
        choices[method] = choice["requested_K"]
        table.extend({k:c[k] for k in ["method","requested_K","retained_K","validation_MSE",
                                       "seconds","process_peak_mib","sweeps","converged"]} for c in candidates)
    if "cling" in methods:
        candidates = []
        for k in RANKS:
            for prior in ("primary","default_alpha","strong_delta","default_alpha_strong_delta"):
                stem = f"cling-{k}" if prior == "primary" else f"cling-{k}-{prior}"
                record = json.loads((work/(stem+".json")).read_text())
                candidates.append((record["validation_MSE"], k, stem))
                if prior != "primary":
                    table.append({key:record[key] for key in ["method","requested_K","retained_K",
                                  "validation_MSE","seconds","process_peak_mib","sweeps","converged"]}
                                 | {"prior_variant": prior})
        choices["cling_validation_prior"] = min(candidates)[2]
    return choices, table


def scaled_scores(work, method, rank):
    stem = str(rank) if method == "cling_validation_prior" else f"{method}-{rank}"
    with np.load(work/(stem+".npz")) as fit:
        mu, sd = fit["train"].mean(axis=0), fit["train"].std(axis=0)
        sd[sd < 1e-8] = 1
        scores = {s:(fit[s]-mu)/sd for s in ("train","test","platform_test")}
        return scores, np.flatnonzero(fit["keep"]), mu, sd


def fold_labels(labels, field):
    targets = labels["METHYLATION_STATUS" if field == "SECONDARY_METHYLATION" else field].copy()
    if field == "SECONDARY_METHYLATION":
        # Secondary program among non-G-CIMP tumors. Excluding only G-CIMP
        # estimates a distinct target from decoding the G-CIMP call itself.
        targets = targets.where(targets != "G-CIMP")
    return targets


def molecular(scores, labels, ids, method, keep):
    rows = []
    for field in ("G_CIMP_METHYLATION","METHYLATION_STATUS","SECONDARY_METHYLATION","MGMT_STATUS","EXPRESSION_SUBTYPE"):
        target = fold_labels(labels,field)
        y = target.reindex(ids["train"])
        good = y.notna().to_numpy()
        x = scores["train"][good]
        yy = y[good].to_numpy(dtype=str)
        classes = np.unique(yy)
        total = np.sum((x - x.mean(axis=0))**2,axis=0)
        between = sum(np.sum(yy==c) * (x[yy==c].mean(axis=0) - x.mean(axis=0))**2 for c in classes)
        eta2 = np.divide(between,total,out=np.zeros_like(total),where=total>0)
        k = int(np.argmax(eta2))
        for choice, cols in (("one",np.array([k])),("all",np.arange(x.shape[1]))):
            fit = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(x[:,cols], yy)
            for section in ("test","platform_test"):
                ty = target.reindex(ids[section])
                ok = ty.notna().to_numpy()
                if not ok.any():
                    rows.append(dict(method=method, outcome=field, section=section, model=choice, n=0,
                                     factor=int(keep[k])+1, train_eta2=float(eta2[k]), macro_F1=None, class_counts="{}"))
                    continue
                pred = fit.predict(scores[section][ok][:,cols])
                truth = ty[ok].to_numpy(dtype=str)
                # Score across test-represented classes; report coverage.
                observed = np.unique(truth)
                test_axis = scores[section][ok, k]
                denom = np.sum((test_axis-test_axis.mean())**2)
                gain = sum(np.sum(truth == c) * (test_axis[truth == c].mean() - test_axis.mean())**2 for c in observed)
                eta_test = float(gain / denom) if denom > 0 and len(observed) > 1 else None
                adjusted_test = (1 - (1-eta_test)*(len(truth)-1)/(len(truth)-len(observed))
                                 if eta_test is not None and len(truth) > len(observed) else None)
                rows.append(dict(method=method, outcome=field, section=section, model=choice, n=int(ok.sum()),
                                 factor=int(keep[k])+1,train_eta2=float(eta2[k]),
                                 frozen_axis_test_eta2=eta_test if choice=="one" else None,
                                 frozen_axis_test_adjusted_R2=adjusted_test if choice=="one" else None,
                                 macro_F1=float(f1_score(truth,pred,labels=observed,average="macro",zero_division=0)),
                                 class_counts=json.dumps(pd.Series(truth).value_counts().to_dict())))
    return rows
