"""Recompute the CLING comparisons for Figures 1 and 2 and Tables B.2 and B.3.

Each test uses the same 25 simulated datasets, matched by condition and seed.
The BH families include all eligible CLING contrasts before we select a
comparator for each bracket. The extra columns report three sensitivity checks.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean, median
import csv
import math

import numpy as np
from scipy.stats import rankdata, wilcoxon

from .table_render import table_data as table_data, write_tables

ATTEMPTS = Path(__file__).with_name("attempts.csv")
DESIGN = ATTEMPTS.parent.parent / "conditions.txt"
COMPARISONS = "All-CLING-comparisons.csv"
SWEEPS = {
    "sweep_K": (1, "Planted factors (K)"),
    "sweep_noise": (1, "Noise SD"),
    "sweep_sparsity": (1, "Sparsity"),
    "t2_1_heavytail": (2, "Degrees of freedom"),
    "t2_3_correlated": (2, "Adjacent correlation"),
    "t2_4_heteroscedastic_perfeature": (2, "Log-SNR spread"),
    "sweep_N": (2, "Sample size (N)"),
}
METRICS = {"factor_recovery": "Matched absolute Spearman correlation",
           "loading_jaccard": "Feature Jaccard index"}
NAMES = {"cling": "CLING", "cling_mgp": "CLING-MGP", "cling_ard": "CLING-ARD",
         "mofa": "MOFA", "muvi": "MuVI", "pca": "PCA",
         "mojitoo": "MOJITOO", "multigrate": "Multigrate"}
EXTERNAL = {"mofa", "muvi", "pca", "mojitoo", "multigrate"}
SEEDS = range(25)


def _scores(attempts_path):
    """Align the primary arms only. Figure B.6 is descriptive and has no brackets."""
    design = defaultdict(dict)
    for i, line in enumerate(DESIGN.read_text().splitlines(), 1):
        sweep, level = line.split()
        if sweep in SWEEPS:
            design[sweep][f"B{i:02}"] = float(level)
    if any(len(design[s]) != 4 for s in SWEEPS):
        raise ValueError("Expected four levels per sweep in the simulation design")
    scores = defaultdict(dict)
    seen = set()
    with Path(attempts_path).open(newline="") as stream:
        for record in csv.DictReader(stream):
            sweep = record["sweep"]
            if sweep not in SWEEPS or record["role"] != "primary":
                continue
            condition, method = record["condition"], record["method"]
            seed, level = int(record["seed"]), float(record["value"])
            key = (condition, method, seed)
            if key in seen or seed not in SEEDS or design[sweep].get(condition) != level:
                raise ValueError(f"Duplicate or invalid simulation pairing {key}")
            seen.add(key)
            missing = sweep == "t2_1_heavytail" and level == 1 and method == "mojitoo"
            if record["status"] != ("no_embedding" if missing else "returned"):
                raise ValueError(f"Unexpected fit status for {key}")
            for metric in METRICS:
                if missing or (metric == "loading_jaccard" and method == "multigrate"):
                    if record[metric]:
                        raise ValueError(f"Unexpected {metric} for {key}")
                    continue
                value = float(record[metric])
                if not 0 <= value <= 1 + 1e-10:
                    raise ValueError(f"Invalid {metric} for {key}")
                scores[condition, metric, method][seed] = value

    expected = {(c, m, seed) for sweep, (fig, _) in SWEEPS.items()
                for c in design[sweep] for m in (NAMES if fig == 1 else EXTERNAL | {"cling"})
                for seed in SEEDS}
    if seen != expected:
        raise ValueError(f"Missing or unexpected primary simulation pairs: {sorted(seen ^ expected)[:5]}")
    return design, scores


def _bh(pvalues):
    """Step-up Benjamini–Hochberg adjustment, retaining each test's key."""
    adjusted = {}
    bound = 1.0
    keys = sorted(pvalues, key=pvalues.get)
    for rank in range(len(keys), 0, -1):
        key = keys[rank - 1]
        bound = min(bound, pvalues[key] * len(keys) / rank)
        adjusted[key] = bound
    return adjusted


@lru_cache(maxsize=64)
def _rank_mass(weights):
    """Subset counts under equiprobable signs. Twice each midrank is an integer."""
    mass = [1]
    for weight in weights:
        mass = [a + b for a, b in zip(mass + [0] * weight, [0] * weight + mass)]
    return mass


def _details(diff):
    """Directional summaries and two alternative paired tests, omitting zero differences."""
    nonzero = diff[diff != 0]
    ranks = rankdata(abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    weights = tuple(sorted(int(2 * r) for r in ranks))
    mass = _rank_mass(weights)
    wins = int((nonzero > 0).sum())
    losses = len(nonzero) - wins
    exact_tail = sum(mass[:int(2 * min(positive, negative)) + 1])
    sign_tail = sum(math.comb(len(nonzero), j) for j in range(min(wins, losses) + 1))
    return {
        "mean_difference": mean(diff.tolist()), "paired_median_difference": median(diff.tolist()),
        "CLING_higher_n": wins, "comparator_higher_n": losses, "ties": len(diff) - len(nonzero),
        "rank_sum_positive": positive, "rank_sum_negative": negative,
        "exact": min(1.0, 2 * exact_tail / 2 ** len(nonzero)),
        "sign": min(1.0, 2 * sign_tail / 2 ** len(nonzero)),
    }


def _marker(q):
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    return "*" if q < 0.05 else "ns"


def _family(sweep, levels, metric, scores):
    """Compute one family across all four levels, then select the plotted contrasts."""
    figure, parameter = SWEEPS[sweep]
    rows = {}
    all_pairs = {}
    for condition, level in levels.items():
        vectors = {m: np.array([scores[condition, metric, m][s] for s in SEEDS])
                   for m in NAMES if (condition, metric, m) in scores}
        means = {m: mean(x.tolist()) for m, x in vectors.items()}
        # Keep CLING first so differences and the signed rank sums have a fixed direction.
        others = sorted(means.keys() - {"cling"}, key=lambda m: (-means[m], m))
        external = next(m for m in others if m in EXTERNAL)
        for left, right in combinations(["cling", *others], 2):
            diff = vectors[left] - vectors[right]
            # With 25 nonzero differences SciPy 1.15 uses the exact distribution
            # unless absolute ranks tie. The conditional test below also handles ties.
            p = wilcoxon(diff, alternative="two-sided", zero_method="wilcox",
                         method="auto", correction=False).pvalue if diff.any() else 1.0
            if not math.isfinite(p):
                raise ValueError(f"Nonfinite p-value for {condition} {metric} {left} {right}")
            key = (condition, left, right)
            all_pairs[key] = float(p)
            if left != "cling":
                continue
            # The stored heavy-tail parameter is inverse degrees of freedom.
            value = round(1 / level) if sweep == "t2_1_heavytail" else level
            rows[key] = dict(
                figure=figure, table=f"B.{figure+1}", condition=condition,
                parameter=parameter, value=f"{value:g}", metric=metric, comparator=right,
                plot=right == others[0], external=right == external, n_pairs=len(diff),
                CLING_mean=means[left], comparator_mean=means[right], raw_p=float(p),
                **_details(diff)
            )

    all_q = _bh(all_pairs)
    adjusted = {field: _bh({k: r[field] for k, r in rows.items()})
                for field in ("raw_p", "exact", "sign")}
    for key, row in rows.items():
        q = adjusted["raw_p"][key]
        positive = row["rank_sum_positive"]
        negative = row["rank_sum_negative"]
        direction = "CLING" if positive > negative else NAMES[row["comparator"]]
        row.update(
            BH_family_size=len(rows), q_BH=q, star=_marker(q),
            larger_signed_rank_sum=direction if positive != negative else "Tie",
            opposite_mean_direction=q < 0.05 and (positive - negative) * row["mean_difference"] < 0,
            exact_midrank_sensitivity_q=adjusted["exact"][key],
            sign_test_sensitivity_q=adjusted["sign"][key],
            all_pairs_BH_sensitivity_q=all_q[key],
        )
        yield row


def compute(attempts_path=ATTEMPTS):
    """Return all CLING contrasts in manuscript order, including unplotted tests."""
    design, scores = _scores(attempts_path)
    return [r for figure in (1, 2) for metric in METRICS
            for sweep, (panel, _) in SWEEPS.items() if panel == figure
            for r in _family(sweep, design[sweep], metric, scores)]


def figure_comparisons(records=ATTEMPTS):
    """The renderer consumes the same bracket decisions as the two tables."""
    if isinstance(records, (str, Path)):
        records = compute(records)
    return [dict(figure=str(r["figure"]), condition=r["condition"], reference="cling",
                 metric="Spearman" if r["metric"] == "factor_recovery" else "Jaccard",
                 comparator=r["comparator"], n_pairs=str(r["n_pairs"]),
                 CLING_mean=str(r["CLING_mean"]), comparator_mean=str(r["comparator_mean"]),
                 q_BH=str(r["q_BH"]), star=r["star"])
            for r in records if r["plot"]]


def _publication_record(r):
    return {
        "Figure": r["figure"], "Table": r["table"], "Condition ID": r["condition"],
        "Varied parameter": r["parameter"], "Parameter value": r["value"],
        "Recovery metric": METRICS[r["metric"]], "Reference": "CLING",
        "Comparator": NAMES[r["comparator"]], "In figure bracket": "Yes" if r["plot"] else "No",
        "Highest external mean": "Yes" if r["external"] else "No",
        "Paired seeds": r["n_pairs"], "CLING mean": r["CLING_mean"],
        "Comparator mean": r["comparator_mean"],
        "Mean paired difference (CLING minus comparator)": r["mean_difference"],
        "Median paired difference (CLING minus comparator)": r["paired_median_difference"],
        "Seeds with higher CLING score": r["CLING_higher_n"],
        "Seeds with higher comparator score": r["comparator_higher_n"],
        "Tied scores": r["ties"], "Positive rank sum": r["rank_sum_positive"],
        "Negative rank sum": r["rank_sum_negative"], "Two-sided Wilcoxon signed-rank p": r["raw_p"],
        "Tests in BH family (parameter and metric)": r["BH_family_size"],
        "BH-adjusted q": r["q_BH"], "Significance marker": r["star"],
        "Method with larger signed-rank sum": r["larger_signed_rank_sum"],
        "Higher mean and larger signed-rank sum differ at q below 0.05":
            "Yes" if r["opposite_mean_direction"] else "No",
        "Sensitivity (exact signed-rank test with midranks) BH q": r["exact_midrank_sensitivity_q"],
        "Sensitivity (two-sided sign test) BH q": r["sign_test_sensitivity_q"],
        "Sensitivity (BH across all method pairs in sweep and metric) q": r["all_pairs_BH_sensitivity_q"],
    }


def generate(destination, attempts_path=ATTEMPTS):
    """Write all 298 contrasts and both LaTeX tables. Return inputs for figure_comparisons."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    records = compute(attempts_path)
    csv_path = destination / COMPARISONS
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(_publication_record(records[0])))
        writer.writeheader()
        writer.writerows(map(_publication_record, records))
    write_tables(destination, csv_path)
    return records
