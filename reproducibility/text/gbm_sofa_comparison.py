"""SOFA against CLING on the GBM methylation axes (Appendix C.4.2, "Semi-supervised SOFA").

Seed-paired comparisons over the 25 fits: two-sided Wilcoxon signed-rank tests and two one-sided
t-tests (TOST) on the per-seed differences, for the G-CIMP axis, methylation status and the second
methylation program.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper import GBM_SUMMARY  # noqa: E402

MARGINS = (0.01, 0.02, 0.05)


def paired_scores():
    """Per-seed adjusted R2 of CLING and SOFA, paired by seed."""
    tidy = pd.read_csv(GBM_SUMMARY / "tidy.csv")
    programs = pd.read_csv(GBM_SUMMARY / "catalog" / "methylation_program_contrast.csv")

    def pair(frame, key, column):
        wide = frame[frame[key].isin(["cling", "sofa"])].pivot(index="seed", columns=key, values=column).dropna()
        if list(wide.index) != list(range(25)):
            raise ValueError("Missing a paired CLING or SOFA fit")
        return wide["cling"].to_numpy(), wide["sofa"].to_numpy()

    return {"G-CIMP axis": pair(tidy, "method", "assocmax_gcimp"),
            "Methylation status": pair(tidy, "method", "assocmax_methylation_status"),
            "Second methylation program": pair(programs, "method_key", "second_meth")}


def tost(differences, margin):
    """p-value of two one-sided t-tests for a mean difference within +/- margin."""
    lower = ttest_1samp(differences, -margin, alternative="greater").pvalue
    upper = ttest_1samp(differences, margin, alternative="less").pvalue
    return max(lower, upper)


def main():
    rows, results = [], {}
    for endpoint, (cling, sofa) in paired_scores().items():
        difference = cling - sofa
        result = {"CLING": cling.mean(), "SOFA": sofa.mean(), "seeds": len(difference),
                  "Wilcoxon p": wilcoxon(cling, sofa).pvalue}
        result.update({f"TOST p (+/-{m})": tost(difference, m) for m in MARGINS})
        results[endpoint] = result
        rows.append({"Endpoint": endpoint, **result})
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(pd.DataFrame(rows).to_string(index=False), "\n")

    g, m, s = results["G-CIMP axis"], results["Methylation status"], results["Second methylation program"]
    checks = [("G-CIMP axis, CLING", f"{g['CLING']:.3f}", "0.903"),
              ("G-CIMP axis, SOFA", f"{g['SOFA']:.3f}", "0.898"),
              ("Methylation status, CLING", f"{m['CLING']:.3f}", "0.911"),
              ("Methylation status, SOFA", f"{m['SOFA']:.3f}", "0.904"),
              ("Second methylation program, CLING", f"{s['CLING']:.3f}", "0.742"),
              ("Second methylation program, SOFA", f"{s['SOFA']:.3f}", "0.714"),
              ("G-CIMP axis, Wilcoxon p", f"{g['Wilcoxon p']:.3f}", "0.011"),
              ("Second methylation program, Wilcoxon p", f"{s['Wilcoxon p']:.0e}", "4e-07"),
              ("G-CIMP axis, equivalent at +/-0.01", str(g["TOST p (+/-0.01)"] < 0.05), "True"),
              ("Methylation status, equivalent at +/-0.02", str(m["TOST p (+/-0.02)"] < 0.05), "True"),
              ("Second methylation program, equivalent at +/-0.02", str(s["TOST p (+/-0.02)"] < 0.05), "False"),
              ("Second methylation program, equivalent at +/-0.05", str(s["TOST p (+/-0.05)"] < 0.05), "True")]
    agree = 0
    for label, ours, printed in checks:
        same = ours == printed
        agree += same
        print(f"{label:52s} {ours:>7s} (printed {printed})" + ("" if same else "  differs"))
    print(f"{agree} of {len(checks)} printed values reproduced.")
    if agree != len(checks):
        raise ValueError("Printed results differ from the computed results")


if __name__ == "__main__":
    main()
