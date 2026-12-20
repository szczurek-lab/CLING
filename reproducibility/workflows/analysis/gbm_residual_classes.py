"""Decode methylation class within labelled G-CIMP-negative patients.

These factor fits saw the whole cohort before classifier cross-validation.
Only the classifier and the choice of single factor are fold-specific. Export
aggregate repeat-fit metrics and report the estimand as transductive decoding.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gbm_retained_thresholds import categorical_association


def score(z, labels, splits, mode):
    predicted = np.empty(len(labels), dtype=object)
    for train, valid in splits:
        if mode == "single":
            r2 = categorical_association(pd.Series(labels[train]), z[train])
            columns = [int(np.argmax(r2))]
        else:
            columns = np.arange(z.shape[1])
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
        model.fit(z[train][:,columns], labels[train])
        predicted[valid] = model.predict(z[valid][:,columns])
    return balanced_accuracy_score(labels, predicted)
