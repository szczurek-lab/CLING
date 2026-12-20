"""Independent categorical association check for the GBM retention analysis."""
import numpy as np


def categorical_association(values, scores):
    seen = values.notna()
    labels = values[seen].to_numpy(dtype=str)
    observed = scores[seen.to_numpy()]
    classes = np.unique(labels)
    if len(classes) < 2 or len(observed) <= len(classes):
        raise ValueError("Insufficient labels for factor-association estimation")
    mean = observed.mean(axis=0)
    between = sum((labels == c).sum() * (observed[labels == c].mean(axis=0) - mean) ** 2
                  for c in classes)
    total = ((observed - mean) ** 2).sum(axis=0)
    raw = np.divide(between, total, out=np.zeros_like(total), where=total > 0)
    return np.maximum(0, 1 - (1 - raw) * (len(observed)-1) / (len(observed)-len(classes)))
