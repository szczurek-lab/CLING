"""Appendix D.3. Compare CLING settings on GBM using the same ten seeds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper import GBM_SUMMARY  # noqa: E402

# K mean (sample SD), G-CIMP, methylation, second methylation, |r|, count with |r| ≤ .10
EXPECTED = {
    "gbm":  ("27.0 (0.0)", "0.903", "0.912", "0.743", "0.010", 10),
    "K50":  ("28.1 (0.6)", "0.921", "0.929", "0.743", "0.039", 10),
    "K75":  ("27.1 (0.6)", "0.920", "0.927", "0.745", "0.044", 10),
    "e103": ("27.1 (0.3)", "0.903", "0.911", "0.744", "0.012", 10),
    "e105": ("27.1 (0.3)", "0.903", "0.911", "0.743", "0.011", 10),
    "e111": ("27.1 (0.3)", "0.903", "0.912", "0.743", "0.010", 10),
    "e147": ("24.0 (0.0)", "0.900", "0.910", "0.739", "0.011", 10),
    "e210": ("14.0 (0.0)", "0.883", "0.888", "0.627", "0.107", 0),
    "e310": ("13.0 (0.0)", "0.868", "0.874", "0.633", "0.117", 0),
}
METRICS = ["assocmax_gcimp", "assocmax_methylation_status", "second_meth", "abs_orth_r"]


def check():
    data = pd.read_csv(GBM_SUMMARY / "sensitivity_by_seed.csv", float_precision="round_trip")
    index = data.set_index(["setting", "seed"], verify_integrity=True).index
    if set(index) != {(k, s) for k in EXPECTED for s in range(10)}:
        raise ValueError("Missing or inconsistent settings for seeds 0–9")
    if not data.qualified.eq(True).all() or not np.isfinite(data[["K_eff", *METRICS]]).all().all():
        raise ValueError("Unresolved GBM sensitivity fits")
    detected = (data.second_meth >= .40) & (data.second_gcimp < .10) & (data.second_idh1 < .10)
    if not detected.all() or not detected.equals(data.second_program):
        raise ValueError("The second methylation pattern must meet the specified association thresholds")
    weak = data.abs_orth_r <= .10
    if not weak.equals(data.orthogonal):
        raise ValueError("Mismatch in the separate weak-correlation criterion")

    baseline = data.query("setting == 'gbm'").set_index("seed").sort_index()
    print("Setting    K (SD)       G-CIMP   Methyl.   Second   |r|     |r| ≤ 0.10")
    for key, expected in EXPECTED.items():
        rows = data[data.setting == key].set_index("seed").sort_index()
        k = rows.K_eff
        result = (f"{k.mean():.1f} ({k.std():.1f})", *(f"{rows[m].mean():.3f}" for m in METRICS),
                  int((rows.abs_orth_r <= .10).sum()))
        print(f"{key:8s}   " + "   ".join(str(x) for x in result))
        if result != expected:
            raise ValueError(f"{key} differs from the GBM sensitivity analysis")
        if key in ("K50", "K75") and not (rows[METRICS[:2]] > baseline[METRICS[:2]]).all().all():
            raise ValueError(f"{key} does not improve both associations in every matched fit")
    return data


if __name__ == "__main__":
    check()
