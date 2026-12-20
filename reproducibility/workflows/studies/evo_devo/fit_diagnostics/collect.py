"""Match the Evo-Devo timing manifest to the scored fits before exporting aggregates."""

from studies.evo_devo.controlled.paths import REPORTED, VIEWS

import numpy as np
import pandas as pd


def resources(manifest, evaluated):
    """Check all measured configurations before selecting the seven reported ones."""
    fields = ["node", "job", "cores", "socket", "cpu"]
    m = manifest.sort_values(["seed", "position"])
    if (m[fields].isna().any().any() or not m.groupby("seed")[fields].nunique().eq(1).all().all()
            or m.cpu.nunique() != 1 or m.job.nunique() != 25 or not m.max_threads.between(0, 4).all()
            or not m.cores.str.split(".", regex=False).apply(lambda x: len(x) == len(set(x)) == 4).all()):
        raise ValueError("Hardware or threading differs within a matched allocation")
    if (not m.ok.eq(True).all() or not m.exit.eq(0).all() or not m.N.eq(83).all()
            or not m.samples.gt(0).all() or not m.end_unix.gt(m.start_unix).all()
            or m.groupby("seed").end_unix.shift().gt(m.start_unix).any()
            or not m.groupby("seed").position.apply(lambda x: list(x) == list(range(8))).all()):
        raise ValueError("Failed, overlapping or incomplete fits")
    same = ["K", "fit_seconds", "peak_mib", "node", "embedding_sha"]
    key = ["method", "seed"]
    lhs = m.set_index(key, verify_integrity=True).sort_index()
    rhs = evaluated.set_index(key, verify_integrity=True).sort_index()
    if not lhs.index.equals(rhs.index) or not lhs[same].eq(rhs[same]).all().all():
        raise ValueError("The scored fits differ from the timed fits")
    if not np.isfinite(lhs[["fit_seconds", "peak_mib"]]).all().all():
        raise ValueError("Nonfinite measurements")
    cols = ["K", "full_r2", "fit_seconds", "peak_mib", "final_elbo"] + ["r2_" + v for v in VIEWS]
    result = rhs[cols].join(lhs[["position", "sweeps", "reason"]])
    result["block"] = pd.factorize(lhs.node)[0]
    result["samples"] = lhs.N
    result["reason"] = lhs.reason.where(lhs.index.get_level_values("method") == "cling")
    result = result.rename(columns={"K": "k", "full_r2": "r2", "fit_seconds": "wall_s", "peak_mib": "peak_rss_mib"})
    result = result.reset_index()
    return result[result.method.isin(REPORTED)].sort_values(["seed", "position"])
