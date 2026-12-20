"""Shared code for the scripts that reproduce each table and figure of the CLING paper."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent
WORKFLOWS = ROOT / "workflows"
STUDIES = WORKFLOWS / "studies"
SHARED = STUDIES / "shared"
GBM = WORKFLOWS / "benchmarks" / "real_gbm"
GBM_SUMMARY = GBM / "results" / "summary"
EVO = STUDIES / "evo_devo"
OUTPUT = ROOT / "output"
PAPER_FIGURES = ROOT / "paper_figures"
PRINTED = json.loads((ROOT / "paper_values.json").read_text())

NAMES = {
    "cling": "CLING", "mofa": "MOFA", "muvi": "MuVI", "pca": "PCA", "sofa": "SOFA",
    "mojitoo": "MOJITOO", "mojitoo-official": "MOJITOO", "multigrate-10": "Multigrate, K=10",
    "multigrate-12": "Multigrate (matched)", "multigrate-16": "Multigrate, K=16", "multigrate-25": "Multigrate, K=25",
}
LINEAR = ["cling", "mofa", "muvi", "pca"]
GBM_METHODS = ["cling", "mofa", "muvi", "pca", "sofa"]
GBM_COVARIATES = [("transcriptional_subtype", "Subtype"), ("methylation_status", "Methylation status"),
                  ("gcimp", "G-CIMP"), ("mgmt", "MGMT")]


# --------------------------------------------------------------------------- comparison with the paper
NUMBER = re.compile(r"(?<![\w.])[+\-]?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?")


def printed_numbers(text, percent=False):
    """Numbers in a printed cell with their decimal places."""
    text = text.replace("–", " - ").replace("−", "-")
    if percent:
        found = re.findall(r"\((\d+\.\d+)\)", text) or NUMBER.findall(text)
    else:
        found = NUMBER.findall(text)
    out = []
    for token in found:
        mantissa, _, exponent = token.lower().partition("e")
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        out.append((float(token), decimals - int(exponent or 0)))
    return out


def marks(text):
    """Text of a printed cell other than its numbers, such as significance stars or the methods named."""
    return re.sub(r"\s", "", NUMBER.sub("", text.replace("–", " - ").replace("−", "-")))


def cell_values(cell, percent=False):
    if cell is None:
        return ()
    if isinstance(cell, str):
        return tuple(v for v, _ in printed_numbers(cell, percent))
    if isinstance(cell, (tuple, list)):
        return tuple(float(v) for v in cell)
    return (float(cell),)


def fmt(cell, printed):
    """Format a computed cell with the precision used in the paper."""
    if cell is None:
        return "–"
    if isinstance(cell, str):
        return cell
    values = cell_values(cell)
    places = [d for _, d in printed_numbers(printed)] if printed else []
    def one(v, d):
        return f"{v:.{max(d, 0)}f}" if d >= 0 else f"{v:.1e}"
    parts = [one(v, places[i] if i < len(places) else 3) for i, v in enumerate(values)]
    if len(parts) == 2 and "±" in (printed or "±"):
        return f"{parts[0]} ± {parts[1]}"
    if len(parts) == 2 and "/" in (printed or ""):
        return f"{parts[0]}/{parts[1]}"
    if len(parts) == 2 and "(" in (printed or ""):
        return f"{parts[0]} ({parts[1]})"
    if len(parts) == 2 and " - " in (printed or ""):
        return f"{parts[0]} - {parts[1]}"
    if len(parts) == 3:
        return f"{parts[0]} ({parts[1]}–{parts[2]})"
    return " ".join(parts)


def compare(item, rows, percent=False):
    """Compare every printed value of an item with the reproduced value in the same cell."""
    printed = PRINTED[item]
    if item == "Table C.7":
        printed = [row[:3] for row in printed]
    total = matched = 0
    problems = []
    if len(rows) != len(printed):
        problems.append(f"{len(rows)} rows reproduced, {len(printed)} printed")
    for index, (ours, theirs) in enumerate(zip(rows, printed), start=1):
        where = f"row {index}"
        if len(ours) != len(theirs):
            problems.append(f"{where}: {len(ours)} columns reproduced, {len(theirs)} printed")
        if not ours or not theirs or ours[0] != theirs[0]:
            problems.append(f"{where}: label {ours[:1]} instead of {theirs[:1]}")
        if not ours or not theirs:
            continue
        for column, (cell, text) in enumerate(zip(ours[1:], theirs[1:]), start=1):
            got = cell_values(cell, percent)
            expected = printed_numbers(text, percent)
            if len(got) != len(expected):
                problems.append(f"{where}, column {column}: expected {len(expected)} numbers, got {len(got)}")
                continue
            if cell is None and text != "–":
                problems.append(f"{where}, column {column}: missing value, expected {text!r}")
            for k, (value, decimals) in enumerate(expected):
                total += 1
                tolerance = 0.5 * 10.0 ** (-decimals) * (1 + 1e-9) + 1e-12
                if abs(got[k] - value) <= tolerance:
                    matched += 1
                else:
                    problems.append(f"{theirs[0] or ours[0]}, column {column}: printed {text}, reproduced "
                                    f"{', '.join(f'{v:.6g}' for v in got) or 'nothing'}")
            if isinstance(cell, str) and (marks(cell) or marks(text)):
                total += 1
                if marks(cell) == marks(text):
                    matched += 1
                else:
                    problems.append(f"{theirs[0] or ours[0]}, column {column}: printed {text}, reproduced {cell}")
    return matched, total, problems


def table(item, header, rows, percent=False, note=None, name=None):
    """Save a reproduced table to output/, print it and report its agreement with the paper."""
    OUTPUT.mkdir(exist_ok=True)
    printed = PRINTED[item]
    matched, total, problems = compare(item, rows, percent)
    if problems:
        raise ValueError(f"{item} does not match the paper:\n" + "\n".join(problems[:20]))
    formatted = []
    for r, row in enumerate(rows):
        reference = printed[r] if r < len(printed) else [None] * len(row)
        formatted.append([row[0]] + [fmt(c, reference[i + 1] if i + 1 < len(reference) else None)
                                     for i, c in enumerate(row[1:])])
    frame = pd.DataFrame(formatted, columns=header)
    path = OUTPUT / f"{name or item.replace(' ', '_').replace('.', '')}.csv"
    frame.to_csv(path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.max_colwidth", 60):
        print(f"{item}\n{frame.to_string(index=False)}\n")
    print(f"{len(rows)} row labels and {matched} of {total} value checks passed for {item}. "
          f"Saved to {path.relative_to(ROOT)}")
    if note:
        print(note)
    return True


# --------------------------------------------------------------------------- running workflow scripts
def missing(*paths):
    return [p for p in paths if not Path(p).exists()]


def missing_modules(*names):
    return [n for n in names if importlib.util.find_spec(n) is None]


def run(script, *args, cwd=None):
    result = subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd or ROOT,
                            capture_output=True, text=True)
    if result.returncode:
        lines = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"{script} failed")
    return result.stdout


def deliver(item, produced, reference=None):
    """Copy a produced figure to output/ under the item's name and compare it with the paper."""
    OUTPUT.mkdir(exist_ok=True)
    produced = Path(produced)
    target = OUTPUT / f"{item.replace(' ', '_').replace('.', '')}{produced.suffix}"
    shutil.copyfile(produced, target)
    print(f"{item} written to {target.relative_to(ROOT)}")
    if reference:
        from figure_check import check_figure
        status = check_figure(target, PAPER_FIGURES / reference)
        print(f"Compared with paper_figures/{reference}: {status}")
    return target


def report_unavailable(item, needs, reference=None):
    reason = f"{item} needs " + "; ".join(str(n) for n in needs) + "."
    if os.environ.get("CLING_CHECK_BUNDLE") == "1":
        raise RuntimeError(reason)
    print(reason)
    if reference:
        print(f"Figure in the paper: paper_figures/{reference}")


SIMULATIONS = STUDIES / "simulations" / "controlled"
SIM_OUTPUT = OUTPUT / "simulations" / "controlled"
SIM_FIGURES = ("1", "2", "B3", "B4", "B5", "B6", "D20")


def build_panels():
    """Rebuild the controlled comparisons and figures together, including D.20."""
    from workflows.studies.simulations.controlled.__main__ import build

    SIM_OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(SIMULATIONS, folder)
        names = [f"Figure_{figure}.pdf" for figure in SIM_FIGURES]
        names += ["All-CLING-comparisons.csv", "Table-B2.tex", "Table-B3.tex", "summary.csv"]
        for name in names:
            if not (folder / name).is_file():
                raise FileNotFoundError(f"Simulation workflow did not produce {name}")
        for name in names:
            shutil.copyfile(folder / name, SIM_OUTPUT / name)


def simulation_output():
    if os.environ.get("CLING_PREPARED_PANELS") != "controlled":
        build_panels()
    return SIM_OUTPUT


def simulation_figure(item):
    filename = item.replace(" ", "_").replace(".", "") + ".pdf"
    deliver(item, simulation_output() / filename, filename)


def require_gbm_inputs(run_dir, processed):
    """Check the selected fit against its own run manifest before reading the arrays."""
    if not run_dir or not processed:
        raise ValueError("check-gbm requires GBM_RUN and GBM_DATA on the analysis system")
    base = Path(run_dir).resolve() / "gbm"
    fit = base / "private/6/cling.npz"
    data = Path(processed).resolve()
    for path in (base / "manifest.csv", fit, data / "covariates.tsv", data / "labels.tsv"):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing GBM input: {path.name}")
    with (base / "manifest.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "cling" and r["seed"] == "6"]
    if (len(rows) != 1 or rows[0]["embedding"] != "private/6/cling.npz"
            or hashlib.sha256(fit.read_bytes()).hexdigest() != rows[0]["embedding_sha"]):
        raise ValueError("GBM seed-6 fit does not match the controlled run manifest")


def controlled_gbm_fit():
    """Only explicit private runs may replace the aggregate clinical panels."""
    run_dir = os.environ.get("GBM_RUN")
    if os.environ.get("CLING_CHECK_BUNDLE") == "1":
        return None
    if os.environ.get("CLING_REQUIRE_GBM") == "1":
        require_gbm_inputs(run_dir, os.environ.get("GBM_DATA"))
    if not run_dir:
        return None
    fit = Path(run_dir).resolve() / "gbm" / "private" / "6" / "cling.npz"
    with np.load(fit, allow_pickle=False) as data:
        if data["Z"].shape != (278, 27) or data["samples"].shape != (278,):
            raise ValueError("Expected the 278-patient, 27-factor controlled GBM reference fit")
    return fit


def private_figure_inputs(fit, folder):
    """Adapt the controlled layout without copying the fit into the source tree."""
    link = Path(folder) / "results" / "cling" / "seed6.npz"
    link.parent.mkdir(parents=True)
    link.symlink_to(fit)
    processed = Path(os.environ.get("GBM_DATA", GBM / "data" / "processed")).resolve()
    return ["--results-dir", link.parents[1], "--proc-dir", processed]


def gbm_figure(item, script, args, produced, reference, data=False):
    with tempfile.TemporaryDirectory() as tmp:
        fit = controlled_gbm_fit() if data else None
        if fit is not None:
            inputs = private_figure_inputs(fit, tmp)
        else:
            inputs = ["--results-dir", GBM / "results"]
            if data:
                inputs += ["--proc-dir", GBM / "data" / "processed"]
                if missing(GBM / "results" / "cling" / "seed6.npz", GBM / "data" / "processed"):
                    report_unavailable(item, ["the private GBM run and processed annotations "
                                              "(see workflows/studies/gbm/README.md)"], reference)
                    return
        run(GBM / script, *inputs, *args, "--out-dir", tmp, cwd=GBM)
        deliver(item, Path(tmp) / produced, reference)


# --------------------------------------------------------------------------- table sources
def per_seed(df, by, value):
    g = df.groupby(by)[value]
    return g.mean(), g.std(ddof=1)


def evo_comparisons(scores):
    """Test each exact co-leader against the six alternatives, separately per outcome."""
    if scores.shape != (25, 7) or sorted(scores.index) != list(range(25)) or not np.isfinite(scores).all().all():
        raise ValueError("Expected 25 complete, paired Evo-Devo seeds")
    means = scores.mean()
    leaders = sorted(means.index[means == means.max()])
    contrasts = {}
    for leader in leaders:
        others = sorted(set(scores.columns) - {leader})
        p = []
        for method in others:
            delta = scores[leader] - scores[method]
            p.append(1.0 if (delta == 0).all() else
                     wilcoxon(delta, alternative="two-sided", zero_method="wilcox").pvalue)
        contrasts[leader] = dict(zip(others, false_discovery_control(p, method="bh")))
    return contrasts


def table_1():
    s = pd.read_csv(SHARED / "tables-1-and-2-seed-scores.csv", float_precision="round_trip")
    s = s.query("table == 1 and block == 'prediction'")
    methods = LINEAR + ["mojitoo", "multigrate-16", "multigrate-25"]
    columns = {"age": "Stage-index R2", "species": "Species macro-F1"}
    if len(s) != 350 or set(s.method) != set(methods) or set(s.outcome) != set(columns):
        raise ValueError("Table 1 requires seven specified configurations and two outcomes")
    mean, sd = per_seed(s, ["outcome", "method"], "score")
    rows = [[NAMES[m]] + [(mean[(o, m)], sd[(o, m)]) for o in columns] for m in methods]
    metadata = PRINTED["Table 1 contrasts"]
    for outcome, label in columns.items():
        scores = s[s.outcome == outcome].pivot(index="seed", columns="method", values="score")[methods]
        tests = evo_comparisons(scores)
        if sorted(NAMES[m] for m in tests) != sorted(metadata[label]["leaders"]):
            raise ValueError(f"{label} leaders differ from the Table 1 caption")
        for leader, q in tests.items():
            bold = [leader] + [m for m in q if q[m] >= 0.05]
            if sorted(NAMES[m] for m in bold) != sorted(PRINTED["Table 1 bold"][label]):
                raise ValueError(f"{label} bold group differs for {leader}")
            outside = max((m for m in q if m not in bold), key=lambda m: scores[m].mean())
            if NAMES[outside] != metadata[label]["outside"] or not q[outside] < 0.001:
                raise ValueError(f"{label} comparison with the highest mean outside the bold set differs")
            print(f"{label} — {NAMES[leader]} vs {NAMES[outside]}, q = {q[outside]:.6g}")
        # A tie is explained in the caption, without a star on an arbitrary first column.
        if len(tests) == 1:
            leader = next(iter(tests))
            j = list(columns).index(outcome) + 1
            r = methods.index(leader)
            rows[r][j] = fmt(rows[r][j], PRINTED["Table 1"][r][j]) + "***"
    return table("Table 1", ["Method"] + list(columns.values()), rows)


def scnmt_summary(name):
    folder = STUDIES / "scnmt" / "benchmark_scores"
    with tempfile.TemporaryDirectory() as tmp:
        run(folder / "summarize.py", "--root", tmp, cwd=folder)
        return pd.read_csv(Path(tmp) / name, keep_default_na=False)


def table_2():
    s = scnmt_summary("table2-presentation.csv").set_index(["block", "outcome", "method"], verify_integrity=True)
    methods = LINEAR + ["mojitoo", "multigrate-16", "multigrate-10"]
    outcomes = [("recovery", "celltype_fine", "Cell type (fine)"), ("recovery", "celltype_coarse", "Cell type (coarse)"),
                ("recovery", "stage", "Developmental stage"), ("integration", "overall", "scIB overall"),
                ("integration", "bio", "Biological conservation"), ("integration", "batch", "Batch mixing"),
                ("prediction", "celltype_fine", "Cell type (fine)"), ("prediction", "celltype_coarse", "Cell type (coarse)"),
                ("prediction", "stage", "Developmental stage")]
    rows = []
    for block, outcome, label in outcomes:
        values = s.xs((block, outcome), level=("block", "outcome")).loc[methods]
        bold = [NAMES[m] for m in methods if values.at[m, "bold"]]
        if bold != PRINTED["Table 2 bold"][f"{block}/{outcome}"]:
            raise ValueError(f"Table 2: unexpected bold set for {block}/{outcome}: {bold}")
        rows.append([label] + [f"{r['mean']:.3f} ± {r['sd']:.3f}{r['stars']}" for _, r in values.iterrows()])
    return table("Table 2", ["Metric"] + [NAMES[m] for m in methods], rows,
                 note="Rows 1-3: maximum single-factor adjusted R2; rows 4-6: scIB scores; rows 7-9: random-forest macro-F1.")


def gbm_stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def gbm_tests():
    """Recalculate all 24 paired contrasts used in C.12 and the subset reported in Table 3."""
    scores = pd.read_csv(GBM_SUMMARY / "tidy.csv", float_precision="round_trip")
    records = []
    for kind in ("decode_balacc", "assocmax"):
        for covariate, _ in GBM_COVARIATES:
            metric = f"{kind}_{covariate}"
            w = scores.pivot(index="seed", columns="method", values=metric)
            if set(w.columns) != set(GBM_METHODS) or list(w.index) != list(range(25)) or not np.isfinite(w).all().all():
                raise ValueError(f"{metric} requires all five GBM methods and 25 complete seeds")
            for m in ("mofa", "muvi", "pca"):
                delta = (w.cling - w[m]).to_numpy()
                p = wilcoxon(delta, alternative="two-sided", zero_method="wilcox").pvalue if delta.any() else 1.
                records.append((metric, m, np.median(delta), p))
    values = pd.DataFrame(records, columns=["metric", "method", "median_diff", "wilcoxon_p"])
    values["q_bh"] = false_discovery_control(values.wilcoxon_p, method="bh")
    return values.set_index(["metric", "method"], verify_integrity=True)


def table_3():
    mean = pd.read_csv(GBM_SUMMARY / "summary_mean.csv").set_index("method")
    sd = pd.read_csv(GBM_SUMMARY / "summary_sd.csv").set_index("method")
    tests = gbm_tests()
    rows = []
    labels = dict(GBM_COVARIATES)
    for c in ("gcimp", "methylation_status", "transcriptional_subtype", "mgmt"):
        label = labels[c]
        field = f"assocmax_{c}"
        first, second = mean.loc[LINEAR, field].nlargest(2).index
        if [NAMES[first], NAMES[second]] != PRINTED["Table 3 contrasts"][label]:
            raise ValueError(f"Different top two unsupervised methods for {label}")
        if "cling" not in (first, second):
            raise ValueError("This comparison is outside the Table C.12 family")
        comparator = second if first == "cling" else first
        q = tests.at[(field, comparator), "q_bh"]
        print(f"{label} — {NAMES[first]} vs {NAMES[second]}, q = {q:.6g}")
        cells = [f"{mean.at[m, field]:.3f} ± {sd.at[m, field]:.3f}" +
                 (gbm_stars(q) if m == first else "") for m in GBM_METHODS]
        rows.append([label] + cells)
    return table("Table 3", ["Covariate"] + [NAMES[m] for m in GBM_METHODS], rows,
                 note="Stars compare the two highest unsupervised means using Table C.12 tests. SOFA is guided.")


def significance(item):
    from workflows.studies.simulations.controlled.statistics_sim import table_data

    header, rows = table_data(item, simulation_output() / "All-CLING-comparisons.csv")
    return table(item, header, rows)


def table_c4():
    counts = pd.read_csv(EVO / "benchmark_scores" / "cohort-counts.csv")
    rows = [[g.label, g.n, (g.min_age, g.max_age)] for g in counts.itertuples()]
    return table("Table C.4", ["Species", "Samples", "Developmental time (range)"], rows)


def table_c5():
    folder = EVO / "fit_diagnostics"
    with tempfile.TemporaryDirectory() as tmp:
        work = shutil.copytree(folder, Path(tmp) / "diagnostics")
        run(work / "summarize.py", cwd=work)
        s = pd.read_csv(work / "fit-diagnostics-summary.csv").set_index("method")
    methods = LINEAR + ["mojitoo-official", "multigrate-16", "multigrate-25"]
    rows = [[NAMES[m]] + [(s.loc[m, f"{v}_mean"], s.loc[m, f"{v}_sd"]) for v in ["k", "r2", "wall_s", "peak_rss_mib"]]
            for m in methods]
    return table("Table C.5", ["Method", "K_eff", "Variance explained", "Fit time (s)", "Peak RSS (MiB)"], rows)


def table_c6():
    t = pd.read_csv(EVO / "factor_concentration" / "representative-trajectories.csv")
    species = ["Human", "Mouse", "Opossum", "Rabbit", "Rat"]
    methods = LINEAR + ["mojitoo-official", "multigrate-16", "multigrate-25"]
    rows = []
    for m in methods:
        g = t[t.method == m]
        rows.append([NAMES[m]] + [spearmanr(g[g.species == sp].stage_index, g[g.species == sp].oriented_score).statistic
                                  for sp in species])
    return table("Table C.6", ["Method"] + species, rows)


def table_c7():
    folder = STUDIES / "scnmt" / "benchmark_scores"
    rows = runpy.run_path(str(folder / "summarize.py"))["cohort_rows"](folder / "cohort-counts.csv")
    # The fourth column is editorial prose, outside the three columns computed here.
    return table("Table C.7", ["Covariate", "Classes (occurrence %)", "N"], rows, percent=True)


def table_c8():
    folder = STUDIES / "scnmt" / "fit_diagnostics"
    module = runpy.run_path(str(folder / "summarize.py"))
    diagnostics = module["diagnostics"](folder).set_index(["method", "metric"], verify_integrity=True)
    rows = []
    for m in module["METHODS"]:
        row = [NAMES[m]]
        for metric in ("loading_stability", "max_abs_r", "K", "fit_seconds", "peak_mib"):
            if metric == "loading_stability" and m not in LINEAR:
                row.append(None)
            else:
                record = diagnostics.loc[(m, metric)]
                row.append((record["mean"], record["sd"]))
        rows.append(row)
    e = scnmt_summary("endpoint-summary.csv").query("block == 'component'").set_index(["outcome", "method"])
    order = LINEAR + ["mojitoo", "multigrate-16", "multigrate-10"]
    for components in (["ari", "nmi", "asw_label", "clisi", "isolated_label_asw"],
                       ["asw_batch", "ilisi", "kbet_per_label", "graph_connectivity", "pcr_comparison"]):
        for m in order:
            rows.append([NAMES[m]] + [(e.loc[(c, m), "mean"], e.loc[(c, m), "sd"]) for c in components])
    return table("Table C.8", ["Method", "Column 1", "Column 2", "Column 3", "Column 4", "Column 5"], rows,
                 note="Rows 1-7: loading stability, redundancy, retained dimensions, fit time (s), peak RSS (MiB). "
                      "Rows 8-14: ARI, NMI, cell-type ASW, cell-type LISI, isolated-label ASW. "
                      "Rows 15-21: batch ASW, batch LISI, kBET, graph connectivity, PCR.")


def table_c9():
    """Join panels A and B on method, preserving the manuscript column order."""
    folder = STUDIES / "pbmc" / "table_c9"
    run(folder / "summarize.py", "--check")
    summary = pd.read_csv(folder / "table-c9.csv", float_precision="round_trip")
    summary = summary.set_index("method", verify_integrity=True)
    metrics = ["fit_seconds", "peak_mib", "max_adj_r2", "asw_label", "ari", "nmi",
               "clisi", "graph_connectivity"]
    labels = {"multigrate-16": "Multigrate (16)", "multigrate-12": "Multigrate (12)"}
    rows = []
    for method in [*LINEAR, "mojitoo-official", "multigrate-16", "multigrate-12"]:
        record = summary.loc[method]
        dagger = "†" if method in {"pca", "mojitoo-official"} else ""
        rows.append([labels.get(method, NAMES[method]), record.median_K, record.stability,
                     record.nn15_percent, f"{record.redundancy:.3f}{dagger}",
                     *[(record[f"{metric}_mean"], record[f"{metric}_sd"]) for metric in metrics]])
    return table("Table C.9", ["Method", "K", "Factor stability", "Neighbourhood stability (%)",
                               "Redundancy", "Fit time (s)", "Peak RSS (MiB)", "Max. adjusted R²",
                               "ASW", "ARI", "NMI", "cLISI", "Connectivity"], rows,
                 note="† Orthogonal by construction. Panel B starts at maximum adjusted R².")


def table_c10():
    mean = pd.read_csv(GBM_SUMMARY / "summary_mean.csv").set_index("method")
    sd = pd.read_csv(GBM_SUMMARY / "summary_sd.csv").set_index("method")
    rows = [[NAMES[m]] + [(mean.loc[m, f"decode_balacc_{c}"], sd.loc[m, f"decode_balacc_{c}"]) for c, _ in GBM_COVARIATES]
            for m in GBM_METHODS]
    d = pd.read_csv(SHARED / "gbm-non-gcimp-decoding.csv").set_index(["method", "mode"])
    rows += [[NAMES[m]] + [(d.loc[(m, mode), "mean_balanced_accuracy"], d.loc[(m, mode), "seed_sd"]) for mode in ["full", "single"]]
             for m in GBM_METHODS]
    return table("Table C.10", ["Method", "Column 1", "Column 2", "Column 3", "Column 4"], rows,
                 note="Rows 1-5: balanced accuracy from all factors (subtype, methylation, G-CIMP, MGMT). "
                      "Rows 6-10: methylation class among non-G-CIMP patients from all factors and from one factor.")


def gbm_resources():
    """Mean and s.d. of each method's fit time and peak memory over its 25 GBM benchmark fits."""
    fits = pd.read_csv(GBM_SUMMARY / "tidy.csv").groupby("method")
    return pd.DataFrame({"fit_mean_s": fits.wall_time_s.mean(), "fit_sd_s": fits.wall_time_s.std(),
                         "peak_mean_mib": fits.peak_rss_mb.mean(), "peak_sd_mib": fits.peak_rss_mb.std()})


def table_c11():
    mean = pd.read_csv(GBM_SUMMARY / "summary_mean.csv").set_index("method")
    sd = pd.read_csv(GBM_SUMMARY / "summary_sd.csv").set_index("method")

    def diagnostic(method, field):
        # The supplement omits s.d. for constant counts and numerical zero correlations.
        spread = sd.loc[method, field]
        value = mean.loc[method, field]
        return value if abs(spread) < 1e-12 else (value, spread)

    resources = gbm_resources()
    rows = []
    for m in GBM_METHODS:
        r = resources.loc[m]
        time, peak = (r.fit_mean_s, r.fit_sd_s), (r.peak_mean_mib, r.peak_sd_mib)
        rows.append([NAMES[m], (mean.loc[m, "K_eff"], sd.loc[m, "K_eff"]), mean.loc[m, "var_expr"], mean.loc[m, "var_meth"],
                     diagnostic(m, "n_batch_flagged"), mean.loc[m, "max_tss_assoc"],
                     diagnostic(m, "factor_factor_maxcorr"), time, peak])
    return table("Table C.11", ["Method", "K_eff", "Var. expression", "Var. methylation", "Batch factors", "Max TSS",
                                "Max |r|", "Fit time (s)", "Peak RSS (MiB)"], rows)


def table_c12():
    s = gbm_tests()
    rows = []
    for kind in ["assocmax", "decode_balacc"]:
        for c, label in [("gcimp", "G-CIMP"), ("methylation_status", "methylation"),
                         ("transcriptional_subtype", "subtype"), ("mgmt", "MGMT")]:
            cells = []
            for m in ["mofa", "muvi", "pca"]:
                r = s.loc[(f"{kind}_{c}", m)]
                stars = gbm_stars(r.q_bh)
                delta = f"{r.median_diff:+.2f}"
                if kind == "decode_balacc" and delta in ("+0.00", "-0.00"):
                    delta = "0.00"
                cells.append(delta + stars)
            rows.append([label] + cells)
    return table("Table C.12", ["Covariate", "vs MOFA", "vs MuVI", "vs PCA"], rows,
                 note="Rows 1-4: maximum single-factor association; rows 5-8: decoding balanced accuracy.")


PROGRAMS = {6: "oxidative phosphorylation", 12: "cholesterol", 24: "MYC targets", 3: "interferon, subtype", 8: "EMT",
            13: "interferon", 16: "proliferation", 20: "EMT, mTORC1", 27: "hypoxia, mTORC1"}


def table_c13():
    s = pd.read_csv(GBM_SUMMARY / "catalog" / "loading_stability_cling_summary.csv")
    s = s.set_index("target", verify_integrity=True).loc[[f"factor_{i}" for i in PROGRAMS]].reset_index()

    def number(target):
        return int(str(target).rsplit("_", 1)[-1])

    rows = [[f"factor_{number(r.target)} ({PROGRAMS[number(r.target)]})", (r.n_found, r.n_seeds), (r.mean_abscos, r.sd_abscos),
             r.min_abscos] for r in s.itertuples()]
    return table("Table C.13", ["Program", "Recovery", "Mean |cos| (s.d.)", "Min |cos|"], rows)


def table_c14():
    p = pd.read_csv(STUDIES / "gbm" / "validation" / "all_methods" / "molecular-performance.csv").query("model == 'one'")
    p = p.set_index(["section", "outcome", "method"])
    rows = []
    for section, platform in [("test", "HM27"), ("platform_test", "HM450")]:
        for outcome, label in [("G_CIMP_METHYLATION", "G-CIMP"), ("SECONDARY_METHYLATION", "Non-G-CIMP methylation class")]:
            rows.append([platform, label, p.loc[(section, outcome, "cling"), "n"]] +
                        [p.loc[(section, outcome, m), "frozen_axis_test_adjusted_R2"] for m in GBM_METHODS])
    return table("Table C.14", ["Test set", "Endpoint", "n"] + [NAMES[m] for m in GBM_METHODS], rows)


def table_c15():
    f = pd.read_csv(STUDIES / "gbm" / "survival" / "results" / "per_fit.csv")
    rows = []
    for m in GBM_METHODS:
        g = f[f.method == m].sort_values("minority_arm_hr_age")
        middle = g.iloc[len(g) // 2]
        rows.append([NAMES[m], g.gcimp_factor_mixture_vs_gcimp_accuracy.median(), g.gcimp_factor_minority_n.median(),
                     (middle.minority_arm_hr_age, middle.minority_arm_hr_age_low, middle.minority_arm_hr_age_high),
                     g.gcimp_factor_c_split.median(), g.gcimp_factor_c_factor.median()])
    return table("Table C.15", ["Method", "Agreement with G-CIMP", "Smaller group (n)", "Age-adjusted HR (95% CI)",
                                "Harrell's C (split)", "Harrell's C (factor)"], rows)


# --------------------------------------------------------------------------- Appendix D
PBMC_THRESHOLDS = STUDIES / "pbmc" / "threshold_sensitivity"
GBM_THRESHOLDS = STUDIES / "gbm" / "validation" / "cutoff_sensitivity"


def checked_appendix_d_table(item, header, rows, note):
    """Check all cell strings, including labels and published precision, before writing."""
    reference = PRINTED[item]
    if len(rows) != len(reference):
        raise ValueError(f"{item}: {len(rows)} rows computed, {len(reference)} printed")
    for i, (row, expected) in enumerate(zip(rows, reference), start=1):
        if row != expected:
            raise ValueError(f"{item}, row {i}: computed {row}, printed {expected}")

    frame = pd.DataFrame(rows, columns=header)
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{item.replace(' ', '_').replace('.', '')}.csv"
    frame.to_csv(path, index=False)
    print(f"{item}\n{frame.to_string(index=False)}\n{note}")
    print(f"All {frame.size} displayed cells match the paper. Saved to {path.relative_to(ROOT)}")
    return True


def table_d16():
    run(PBMC_THRESHOLDS / "score.py", "verify")
    labels = {"T": "T cells", "Mono_CD14": "CD14 monocytes", "B": "B cells",
              "Mono_CD16": "CD16 monocytes", "NK": "NK cells", "DC": "Dendritic cells", "Platelet": "Platelets"}
    counts = pd.read_csv(PBMC_THRESHOLDS / "types.csv").set_index("cell_type", verify_integrity=True)["cells"]
    if set(counts.index) != set(labels):
        raise ValueError("Table D.16: cell types differ from those in the paper")
    cuts = pd.read_csv(PBMC_THRESHOLDS / "cuts.csv").set_index(["cut", "seed"], verify_integrity=True)
    recalls = [f"recall_{key}" for key in labels]
    groups = {"No threshold": ([0.0], 30), "0.25–1%": ([0.0025, 0.005, 0.01], 12),
              "2%": ([0.02], 3), "5%": ([0.05], 1)}
    means = {}
    for label, (thresholds, n_factors) in groups.items():
        by_cut = []
        for threshold in thresholds:
            part = cuts.loc[threshold, ["factors", *recalls]].sort_index()
            if part.index.tolist() != list(range(25)) or not part["factors"].eq(n_factors).all():
                raise ValueError(f"Table D.16, {threshold:g}: expected seeds 0–24 with {n_factors} retained factors")
            if not np.isfinite(part[recalls].to_numpy()).all():
                raise ValueError(f"Table D.16, {threshold:g}: missing or non-finite recall")
            by_cut.append(part[recalls])
        if any(not by_cut[0].equals(other) for other in by_cut[1:]):
            raise ValueError(f"Table D.16: per-seed recalls differ within {label}")
        means[label] = 100 * by_cut[0].mean()

    rows = []
    for key, name in labels.items():
        n = counts.at[key]
        rows.append([name, f"{n:,d} ({100 * n / counts.sum():.1f})",
                     *[f"{means[label][f'recall_{key}']:.1f}" for label in groups]])
    rows.append(["Balanced accuracy", "", *[f"{means[group].mean():.1f}" for group in groups]])
    return checked_appendix_d_table("Table D.16", ["Cell type", "Nuclei (%)", *groups], rows,
                                    "Recall (%) over 25 fits. Balanced accuracy is mean recall across types.")


def table_d17():
    ranks = pd.read_csv(GBM_THRESHOLDS / "threshold-ranks.csv").set_index("threshold", verify_integrity=True)
    molecular = pd.read_csv(GBM_THRESHOLDS / "threshold-molecular.csv")
    molecular = molecular.query("method == 'cling' and model == 'one'").set_index(
        ["threshold", "outcome", "section"], verify_integrity=True)
    endpoints = [(outcome, section) for outcome in ("G_CIMP_METHYLATION", "SECONDARY_METHYLATION")
                 for section in ("test", "platform_test")]
    groups = {"0–0.5%": [0.0, 0.0025, 0.005], "1%": [0.01], "2%": [0.02], "5%": [0.05]}
    rows = []
    for label, thresholds in groups.items():
        first = thresholds[0]
        rank = ranks.loc[first]
        scores = molecular.loc[first].loc[endpoints, ["n", "factor", "frozen_axis_test_adjusted_R2"]]
        for cut in thresholds[1:]:
            other = molecular.loc[cut].loc[endpoints, scores.columns]
            if not rank.equals(ranks.loc[cut]) or not scores.equals(other):
                raise ValueError(f"Table D.17: retained factors or test associations differ within {label}")
        rows.append([label, f"{rank['selected']:d}",
                     *[f"{x:.3f}" for x in scores["frozen_axis_test_adjusted_R2"]]])
    header = ["Threshold", "Factors retained", "G-CIMP HM27", "G-CIMP HM450",
              "Methylation class HM27", "Methylation class HM450"]
    return checked_appendix_d_table("Table D.17", header, rows,
                                    "Test adjusted R² for training-selected factors. "
                                    "Methylation class was evaluated among non-G-CIMP tumours.")


# --------------------------------------------------------------------------- figures
def figure_6():
    with tempfile.TemporaryDirectory() as tmp:
        run(GBM / "fig_gsea_programs_col.py", "--out-dir", tmp, cwd=GBM)
        deliver("Figure 6", Path(tmp) / "fig_gsea_programs_col.pdf", "Figure_6.pdf")


def figure_a2():
    with tempfile.TemporaryDirectory() as tmp:
        run(STUDIES / "model" / "shrinkage_illustration" / "make_figure_a2.py", tmp)
        deliver("Figure A.2", Path(tmp) / "Figure_A2.pdf", "Figure_A2.pdf")


def evo_devo_figure(item, name):
    with tempfile.TemporaryDirectory() as tmp:
        run(EVO / "factor_concentration" / "plot_from_tables.py", tmp, "--figure", item.rsplit(".", 1)[1])
        deliver(item, Path(tmp) / name, item.replace(" ", "_").replace(".", "") + ".pdf")


def figure_c11():
    """Replot the seven seed-0 UMAPs after verifying their coordinate digests."""
    folder = STUDIES / "scnmt" / "embedding_umap"
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "Figure_C11.pdf"
        run(folder / "umap_figure.py", "--plot-data", folder / "plot_data.json", "--output", pdf)
        deliver("Figure C.11", pdf, pdf.name)


def figure_c12():
    with tempfile.TemporaryDirectory() as tmp:
        folder = STUDIES / "pbmc" / "enrichment"
        run(folder / "enrich.py", "verify")
        work = Path(tmp) / "results"
        shutil.copytree(folder / "results" / "factors", work / "factors")
        run(folder / "plot_enrichment.py", "--results", work, "--figure", Path(tmp) / "figure.pdf")
        deliver("Figure C.12", Path(tmp) / "figure.pdf", "Figure_C12.pdf")


def figure_c19():
    if missing_modules("pymupdf") and missing_modules("fitz"):
        report_unavailable("Figure C.19", ["PyMuPDF (pip install pymupdf)"], "Figure_C19.pdf")
        return
    with tempfile.TemporaryDirectory() as tmp:
        panels = GBM_SUMMARY / "discover"
        fit = controlled_gbm_fit()
        if fit is not None:
            panels = Path(tmp) / "panels"
            run(GBM / "discover.py", *private_figure_inputs(fit, tmp), *REPRESENTATIVE,
                "--clinical-only", "--out-dir", panels, cwd=GBM)
        run(GBM / "assemble_clinical_fig.py", "--disc-dir", panels, "--out", Path(tmp) / "figure.pdf", cwd=GBM)
        deliver("Figure C.19", Path(tmp) / "figure.pdf", "Figure_C19.pdf")


CATALOG = GBM_SUMMARY / "catalog" / "factor_catalog_cling_seed6.csv"
ASSOCIATIONS = CATALOG.with_name("seed6_assoc.tsv")
CONTRAST = CATALOG.with_name("methylation_program_contrast.csv")
REPRESENTATIVE = ["--method", "cling", "--seed", "6"]
# script, arguments, file it writes, whether it needs the processed data
GBM_FIGURES = {
    "Figure 3": ("fig3_horizontal.py", REPRESENTATIVE + ["--catalog-csv", CATALOG,
                 "--drop-covariates", "OS_MONTHS,KARNOFSKY_PERFORMANCE_SCORE", "--paper"],
                 "factor_covariate_assoc_horizontal_cling_seed6.pdf", False),
    "Figure 4": ("fig_methylation_combined.py", REPRESENTATIVE + ["--summary-csv",
                 GBM_SUMMARY / "catalog" / "methylation_program_contrast_summary.csv"], "meth_programs.pdf", False),
    "Figure 5": ("fig_factor_boxplots.py", REPRESENTATIVE + ["--factors", "5", "--single-col"],
                 "factor5_axis_cling_seed6.pdf", True),
    "Figure C.13": ("fig_convergence.py", ["--seeds", "0,5,11,17,23,24", "--facets", "--ncols", "3",
                                           "--traces-csv", CATALOG.with_name("convergence.csv")],
                    "fig_convergence.pdf", False),
    "Figure C.15": ("factor_variance_ranking.py", REPRESENTATIVE + ["--catalog-csv", CATALOG,
                    "--variance-csv", CATALOG.with_name("figure_C15.csv")],
                    "factor_variance_ranking_cling_seed6.pdf", False),
    "Figure C.16": ("fig_factor_covariate_signif.py", REPRESENTATIVE + ["--catalog-csv", CATALOG,
                    "--significance-csv", CATALOG.with_name("figure_C16.csv")],
                    "fig_factor_covariate_signif_cling_seed6.pdf", False),
    "Figure C.17": ("fig_factor_boxplots.py", REPRESENTATIVE + ["--factors", "2,15,3"],
                    "fig_factor_boxplots_cling_seed6.pdf", True),
    "Figure C.18": ("methylation_axes_embedding.py", REPRESENTATIVE, "fig_methylation_axes_cling_seed6.pdf", True),
}


def gbm(item):
    script, args, produced, data = GBM_FIGURES[item]
    args = list(args)
    if item in ("Figure 3", "Figure 4"):
        # Prefer re-scored associations when reproducing from the original fit.
        fit = GBM / "results" / "cling" / "seed6.npz"
        scored = fit.with_name("seed6_assoc.tsv")
        bundle = os.environ.get("CLING_CHECK_BUNDLE") == "1"
        source = ASSOCIATIONS if bundle or not scored.is_file() else scored
        print(f"{item}: {source.relative_to(ROOT)}")
        args += ["--assoc-tsv", source]
        if item == "Figure 4" and (source == ASSOCIATIONS or not fit.is_file()):
            args += ["--contrast-csv", CONTRAST]
    gbm_figure(item, script, args, produced, item.replace(" ", "_").replace(".", "") + ".pdf", data)
