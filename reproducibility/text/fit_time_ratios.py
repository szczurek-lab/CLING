"""Check the reported fitting-time ratios.

All comparisons use medians of fitting-time ratios within matched seed blocks.
"""
import runpy
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper import STUDIES, GBM_METHODS  # noqa: E402

PRINTED = [("PBMC", "MOFA", "7.37"), ("PBMC", "MuVI", "3.87"), ("GBM", "MOFA", "1.97"), ("GBM", "MuVI", "1.08"),
           ("GBM", "SOFA", "2.90"), ("Evo-Devo", "MOFA", "1.62"), ("Evo-Devo", "MuVI", "2.24"), ("scNMT-seq", "MOFA", "5.38"),
           ("Simulation, N = 500", "MOFA", "3.63"), ("Simulation, N = 1000", "MOFA", "4.37"),
           ("Simulation, N = 2000", "MOFA", "7.25"), ("Simulation, N = 4000", "MOFA", "9.97")]


def gbm_ratios():
    timing = pd.read_csv(STUDIES / "gbm" / "timing" / "results" / "timing-by-seed.csv")
    fits = timing.pivot(index="seed", columns="method", values="time_s")
    if set(fits.columns) != set(GBM_METHODS) or list(fits.index) != list(range(25)) or not fits.gt(0).all().all():
        raise ValueError("Incomplete paired GBM fitting times")
    if timing.duplicated(["seed", "position"]).any() or not timing.groupby(["method", "position"]).size().eq(5).all():
        raise ValueError("Unbalanced GBM fitting order")
    ratios = fits.div(fits.cling, axis=0)
    if (ratios > 1).sum().to_dict() != {"cling": 0, "mofa": 25, "muvi": 16, "pca": 0, "sofa": 25}:
        raise ValueError("Mismatch in counts of paired GBM fits faster with CLING")
    return ratios.median().to_dict()


def main():
    from workflows.studies.simulations.controlled.summary import timing_ratios

    controlled = {"Evo-Devo": STUDIES / "evo_devo" / "fit_diagnostics",
                  "PBMC": STUDIES / "pbmc" / "table_c9", "scNMT-seq": STUDIES / "scnmt" / "fit_diagnostics"}
    paired = {name: runpy.run_path(str(folder / "summarize.py"))["paired_ratios"](folder)
              for name, folder in controlled.items()}
    paired["GBM"] = gbm_ratios()
    paired.update(timing_ratios(STUDIES / "simulations" / "controlled" / "attempts.csv"))
    agree = 0
    for dataset, method, printed in PRINTED:
        ratio = paired[dataset][method.lower()]
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        same = f"{ratio:.{decimals}f}" == printed
        agree += same
        print(f"{dataset:22s} {method:5s} / CLING {ratio:7.2f} median paired ratio (printed {printed})" + ("" if same else "  differs"))
    print(f"{agree} of {len(PRINTED)} ratios reproduced.")
    if agree != len(PRINTED):
        raise ValueError("Printed results differ from the computed results")


if __name__ == "__main__":
    main()
