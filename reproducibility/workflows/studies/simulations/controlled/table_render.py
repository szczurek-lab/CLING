"""Format the paired tests for the manuscript and the numeric reproduction checks."""
from collections import defaultdict
from pathlib import Path
import csv

HEADERS = {
    "Table B.2": ["Metric, setting", "CLING mean", "MGP mean", "Δ vs MGP", "n+ vs MGP",
                  "q vs MGP", "Mark", "MOFA mean", "Δ vs MOFA", "n+ vs MOFA", "q vs MOFA"],
    "Table B.3": ["Metric, setting", "Comparator", "CLING mean", "Other mean", "Δ", "n+", "q", "Mark"],
}
SETTINGS = {
    "Planted factors (K)": "K", "Noise SD": "σ", "Sparsity": "1-θ",
    "Degrees of freedom": "Student t, ν", "Adjacent correlation": "AR(1), ρ",
    "Log-SNR spread": "Spread, λ", "Sample size (N)": "N",
}
FORMULAS = {
    "K": "K", "σ": r"\sigma", "1-θ": r"1{-}\theta",
    "ν": r"\nu", "ρ": r"\rho", "λ": r"\lambda", "N": "N",
}


def _number(value, signed=False):
    x = float(value)
    if 0 < abs(x) < 1e-4:
        base, exponent = format(x, "+.2e" if signed else ".2e").split("e")
        return f"{base}e{int(exponent)}"
    return f"{x:+.6f}" if signed else f"{x:.3g}"


def _results(row):
    return [f"{float(row['Comparator mean']):.6f}",
            _number(row["Median paired difference (CLING minus comparator)"], signed=True),
            row["Seeds with higher CLING score"], _number(row["BH-adjusted q"])]


def table_data(item, comparisons):
    """Return column names and the formatted cells, including B.2's direction flags."""
    groups = defaultdict(list)
    with Path(comparisons).open(newline="") as stream:
        for record in csv.DictReader(stream):
            if item == "Table " + record["Table"]:
                groups[record["Recovery metric"], record["Condition ID"]].append(record)
    if len(groups) != (24 if item == "Table B.2" else 32):
        raise ValueError(f"{item}: missing comparison groups")
    rows = []
    for (metric, _), group in groups.items():
        bracket, = (r for r in group if r["In figure bracket"] == "Yes")
        label = "Spearman" if metric.startswith("Matched") else "Jaccard"
        name = SETTINGS[bracket["Varied parameter"]]
        value = bracket["Parameter value"]
        if name == "Student t, ν" and value == "1":
            name = "Cauchy, ν"
        setting = f"{label}, {name}={value}"
        reference = f"{float(bracket['CLING mean']):.6f}"
        marker = bracket["Significance marker"]
        if item == "Table B.2":
            external, = (r for r in group if r["Highest external mean"] == "Yes")
            if bracket["Comparator"] != "CLING-MGP" or external["Comparator"] != "MOFA":
                raise ValueError("Comparators changed, so the headings of Table B.2 need review")
            if bracket["Higher mean and larger signed-rank sum differ at q below 0.05"] == "Yes":
                setting += "†"
            rows.append([setting, reference, *_results(bracket), marker, *_results(external)])
        else:
            rows.append([setting, bracket["Comparator"], reference, *_results(bracket), marker])
    return HEADERS[item], rows


def _tex_setting(setting):
    prefix, _, expression = setting.rpartition(", ")
    prefix = prefix.replace("Student t", "Student $t$") + ", " if prefix else ""
    symbol, level = expression.rstrip("†").split("=")
    dagger = r"\,$^{\dagger}$" if setting.endswith("†") else ""
    return f"{prefix}${FORMULAS[symbol]}={level}${dagger}"


def _tex_cell(cell, heading):
    if heading == "Mark" and cell != "ns":
        return r"$\scriptstyle " + cell.replace("*", r"\ast") + "$"
    if heading.startswith(("Δ", "q")):
        if "e" in cell:
            base, exponent = cell.split("e")
            cell = base + r"\!\times\!10^{" + exponent + "}"
        return "$" + cell + "$"
    return cell


def write_tables(destination, comparisons):
    for item in HEADERS:
        header, rows = table_data(item, comparisons)
        lines = [PREAMBLE[item]]
        for index, row in enumerate(rows):
            metric, setting = row[0].split(", ", 1)
            if index % (len(rows) // 2) == 0:
                panel = ("Factor recovery (matched absolute Spearman correlation)"
                         if metric == "Spearman" else "Feature recovery (Jaccard index)")
                lines.append(r"\midrule")
                lines.append(r"\multicolumn{" + str(len(header)) + r"}{@{}l}{\emph{" + panel + r"}}\\")
            elif index % 4 == 0:
                lines.append(r"\addlinespace[2.5pt]")
            cells = [_tex_setting(setting)]
            cells.extend(_tex_cell(cell, h) for cell, h in zip(row[1:], header[1:]))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(NOTES[item])
        path = Path(destination) / f"Table-B{item[-1]}.tex"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


PREAMBLE = {
    "Table B.2": r"""\begin{table}[!tp]
\centering
\footnotesize
\caption{Paired comparisons for the linear simulations in Figure~1. CLING-MGP had the highest unrounded mean among the alternatives in all 24 rows and is the comparator in every bracket. MOFA had the highest mean among the external methods in every row. Within each setting, the methods use the same 25 simulated datasets.}
\label{tab:sig_summary_fig1}
\setlength{\tabcolsep}{2.0pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrcrrrr@{}}
\toprule
& CLING & \multicolumn{5}{c}{CLING vs.\ CLING-MGP (bracket)} & \multicolumn{4}{c@{}}{CLING vs.\ MOFA} \\
\cmidrule(lr){3-7}\cmidrule(l){8-11}
Setting & Mean & MGP mean & $\Delta$ & $n_+$ & $q$ & Mark & MOFA mean & $\Delta$ & $n_+$ & $q$ \\""",
    "Table B.3": r"""\begin{table}[!tp]
\centering
\small
\caption{Paired comparisons for the robustness and sample-size simulations in Figure~2. Each bracket compares CLING with the other plotted method with the highest unrounded mean for the indicated metric and setting. Both means and all paired statistics use 25 matched seeds.}
\label{tab:sig_summary}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.02}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrc@{}}
\toprule
Setting & Comparator & CLING mean & Other mean & $\Delta$ & $n_+$ & $q$ & Mark \\""",
}


NOTES = {
    "Table B.2": r"""\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize
$K$ is the planted factor count, $\sigma$ the noise standard deviation and $1-\theta$ the sparsity level.
For each comparator, $\Delta$ is the median paired score difference (CLING minus comparator) and $n_+$ counts the seeds on which CLING scored higher.
The two-sided Wilcoxon signed-rank tests use Benjamini--Hochberg adjustment across all CLING comparisons and all four levels of each sweep, separately for factor recovery (28 tests) and feature recovery (24 tests).
The marker applies to the bracketed comparison only ($\ast\,q<0.05$, $\ast\ast\,q<0.01$, $\ast\ast\ast\,q<0.001$).
\par\smallskip
$^{\dagger}$CLING-MGP had the higher arithmetic mean in these four rows, whereas CLING had the larger signed-rank sum. At $K=15$, for example, CLING had higher factor recovery on 24 seeds, but a larger difference on the remaining seed reversed the ordering of the means.
\end{minipage}
\end{table}""",
    "Table B.3": r"""\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize
$\nu$ denotes degrees of freedom, $\rho$ the correlation between adjacent factors, $\lambda$ the spread of log signal-to-noise ratios across features and $N$ the sample size.
$\Delta$ is the median paired score difference (CLING minus comparator) and $n_+$ counts the seeds on which CLING scored higher.
The two-sided Wilcoxon signed-rank tests use Benjamini--Hochberg adjustment across all available CLING comparisons and all four levels of each sweep, separately for factor recovery (20 tests) and feature recovery (16 tests). The heavy-tailed sweep had 19 and 15 tests, respectively, because MOJITOO returned no embedding under Cauchy noise. Multigrate has no comparable feature recovery score.
Markers denote $\ast\,q<0.05$, $\ast\ast\,q<0.01$, $\ast\ast\ast\,q<0.001$ and ns for $q\geq0.05$.
\end{minipage}
\end{table}""",
}
