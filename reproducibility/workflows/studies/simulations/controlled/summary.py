"""Validate matched blocks and aggregate the primary simulation results."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["K_eff", "var_expl_total", "factor_recovery", "loading_jaccard",
           "loading_precision", "loading_recall", "loading_f1", "fit_seconds", "peak_MiB"]


def read_attempts(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    schedule = pd.read_csv(HERE / "refit/schedule.csv").set_index("block", verify_integrity=True)
    order = frame.sort_values("position").groupby("block").method.agg(" ".join)
    if len(schedule) != 1000 or not order.equals(schedule.order.sort_index()):
        raise ValueError("Methods or run order differ from the 1,000 scheduled blocks")
    if frame.duplicated(["block", "position"]).any() or frame.duplicated(["block", "method"]).any():
        raise ValueError("Duplicated method or position in a block")
    if not (frame.condition + "-" + frame.seed.astype(str).str.zfill(2)).equals(frame.block):
        raise ValueError("Condition, seed and block do not agree")
    groups = frame.groupby("block")
    if (groups[["node", "cores", "machine", "N", "true_K", "sweep", "value"]].nunique() != 1).any().any():
        raise ValueError("Unmatched data, nodes or CPU allocation within a seed")
    if not frame.cores.map(lambda s: len(set(s.split(","))) == 4).all() or not frame.pool_max.eq(4).all():
        raise ValueError("Expected four cores and a four-thread limit")
    if frame.machine.nunique() != 1 or not frame.groupby("condition").node.nunique().eq(25).all():
        raise ValueError("Expected one CPU model and 25 distinct nodes per setting")
    if not np.isfinite(frame[["fit_seconds", "peak_MiB"]]).all().all() or (
        frame[["fit_seconds", "peak_MiB"]] <= 0
    ).any().any():
        raise ValueError("Invalid resource measurements")
    if not frame.position.eq(groups.position.rank(method="dense") - 1).all():
        raise ValueError("Positions must start at zero and be consecutive")
    role = np.select(
        [frame.method.eq("cling_mild"),
         frame.method.isin(["cling_mgp", "cling_ard"]) & frame.family.eq("Robustness")],
        ["prior sensitivity", "additional ablation"], default="primary")
    if not frame.role.eq(role).all():
        raise ValueError("A sensitivity fit has been misclassified")
    return frame


def summarize(attempts, destination):
    """Keep non-returns visible and record available metric denominators explicitly."""
    data = read_attempts(attempts)
    data = data.loc[data.role.eq("primary")].copy()
    data["correct_K"] = data.K_eff.eq(data.true_K).where(data.K_eff.notna())
    data["returned"] = data.status.eq("returned")
    data["at_cap"] = data.reason.eq("cap")
    keys = ["condition", "family", "sweep", "value", "N", "true_K", "method"]
    grouped = data.groupby(keys)
    result = grouped.agg(attempts=("seed", "size"), returned=("returned", "sum"),
                         correct_K=("correct_K", "sum"), stopped_at_limit=("at_cap", "sum"))
    result.loc[result.returned.eq(0), "correct_K"] = np.nan
    metrics = grouped[METRICS].agg(["count", "mean", "std"])
    metrics.columns = ["_".join(pair) for pair in metrics.columns]
    out = result.join(metrics).reset_index()
    if len(out) != 288 or not out.attempts.eq(25).all():
        raise ValueError("Incomplete primary simulation design")
    out.to_csv(Path(destination) / "summary.csv", index=False)
    return out


def timing_ratios(attempts):
    """Divide elapsed times within each block before taking the median over seeds."""
    data = read_attempts(attempts)
    scale = data.loc[data.sweep.eq("sweep_N") & data.role.eq("primary")]
    times = scale.pivot(index=["N", "seed"], columns="method", values="fit_seconds")
    if times.shape != (100, 6) or times.isna().any().any():
        raise ValueError("Incomplete sample-size comparison")
    ratios = times.div(times.cling, axis=0).groupby("N").median()
    return {f"Simulation, N = {n}": row.to_dict() for n, row in ratios.iterrows()}
