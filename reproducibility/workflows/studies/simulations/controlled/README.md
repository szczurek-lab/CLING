# Controlled simulations

From `reproducibility/`, use the [manuscript environment](../../../../README.md#setup-and-verification) to rebuild the simulation figures, tables and text checks from the bundled measurements.

```sh
make -j2 Figure_1 Figure_2 Figure_B3 Figure_B4 Figure_B5 Figure_B6 Figure_D20 Table_B2 Table_B3 fit_time_ratios threshold_sensitivity
```

`output/simulations/controlled/` contains seven PDFs, two LaTeX tables, `summary.csv` (288 primary method–setting combinations) and `All-CLING-comparisons.csv` (298 paired tests, including the 56 plotted comparisons). For new fits, follow the [refit guide](refit/).

## Which runs count?

[The schedule](refit/schedule.csv) pairs all methods on the same simulated views for 25 seeds in each of [40 settings](../conditions.txt). The 1,000 distinct blocks include eight pilot blocks (62 attempts) run under the final protocol.

| Settings | Study | Primary attempts |
| --- | --- | ---: |
| B01–B12 | MOFA generator, Figure B.6 | 2,400 |
| B13–B16, B21–B28 | Linear simulations, Figure 1 | 2,400 |
| B17–B20 | Sample size, Figure 2 | 600 |
| B29–B40 | Robustness, Figure 2 | 1,800 |
| **Total** | | **7,200** |

In [attempts.csv](attempts.csv), select `role = primary` for the paper. All settings include CLING, MOFA, MuVI, PCA, MOJITOO and Multigrate. Figures 1 and B.6 also include CLING-MGP and CLING-ARD. The **650 additional attempts** comprise 600 robustness ablations (`additional ablation`) and 50 mild-shrinkage fits at 2,000 and 4,000 samples (`prior sensitivity`). Both groups are excluded from primary summaries, figures and tests.

## Reading the results

- [Scoring](refit/scoring.py) averages absolute Spearman correlations over one-to-one matched factors. MOJITOO feature recovery uses absolute feature–component associations. Both MOJITOO and Multigrate use linear reconstruction from the full embedding. Multigrate has no comparable feature score.
- Empty scores are excluded by metric. All 25 MOJITOO attempts under Cauchy noise returned no embedding but retain resource measurements. The one-factor fallback applied to 16 MOFA and 25 MuVI fits under Cauchy noise. Fits at the iteration limit remain included.
- [Paired Wilcoxon tests](statistics_sim.py) use 25 matched seeds and Benjamini–Hochberg adjustment across all eligible CLING comparisons and four levels per sweep and metric. Brackets compare CLING with the highest-mean plotted alternative. Stars indicate significance. Signed ranks determine direction, which differs from the means in four Figure 1 comparisons (Table B.2). Rankings across 40 settings exclude ablations.
- [Threshold checks](../../../../text/threshold_sensitivity.py) use `factors.csv` and `retention.csv` for 9,000 columns in 300 linear CLING fits at thresholds from 0% to 5%.
- Figure B.5 reports means and sample standard deviations. [Time ratios](../../../../text/fit_time_ratios.py) are medians of comparator time divided by CLING time within each setting and seed, including the 12.65-hour MOFA fit. Methods shared four physical cores per block. Each setting used 25 distinct hosts from a pool of 35.
