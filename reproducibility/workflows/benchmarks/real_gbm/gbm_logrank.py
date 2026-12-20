"""Two-group log-rank score with tied event times and right censoring."""

import numpy as np
from scipy import stats


def logrank2(times, events, group):
    """Return the one-degree-of-freedom statistic and its two-sided p-value."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events)
    g = np.asarray(group)
    if (
        t.ndim != 1
        or t.shape != e.shape
        or e.shape != g.shape
        or not np.isfinite(t).all()
        or not np.isin(e, [0, 1]).all()
        or not np.isin(g, [0, 1]).all()
    ):
        raise ValueError("Expected finite times and aligned binary status and group")
    g = g.astype(bool)
    ts = np.unique(t[e == 1])
    at_risk = t[None, :] >= ts[:, None]
    death = (t[None, :] == ts[:, None]) & (e[None, :] == 1)
    n = at_risk.sum(1)
    d = death.sum(1)
    f = (at_risk & g).sum(1) / n
    # In a singleton risk set observed and expected counts agree exactly.
    # Both the score and the variance then receive zero contribution.
    u = np.sum((death & g).sum(1) - d * f)
    var = np.sum(d * f * (1.0 - f) * (n - d) / np.maximum(n - 1, 1))
    if var <= 0:
        return float("nan"), float("nan")
    stat = float(u * u / var)
    return stat, float(stats.chi2.sf(stat, df=1))
