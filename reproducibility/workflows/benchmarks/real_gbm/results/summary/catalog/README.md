# GBM factor summaries

The controlled comparison used 25 seeds for each of five methods. Seed 6
had the largest final CLING ELBO. It retained 27 factors. The figure
catalog and association matrix refer to this fit.

- `seed6_assoc.tsv` contains adjusted R² for ten covariates.
  [The scoring function](../../../scoring.py) uses indicator variables for
  categorical covariates and ranks for numeric covariates. It clips adjusted
  R² to [0, 1]. Figure 3 displays eight covariates, excluding survival time
  and Karnofsky score, for 216 cells. Numeric labels start at 0.05 and the
  colour scale saturates at 0.9.
- `factor_catalog_cling_seed6.csv` gives the factor order within the four
  categories. `figure_C15.csv` uses the ordering by variance.
  `figure_C16.csv` has 243 tests with a common Benjamini–Hochberg correction.
- `age.csv` separates the unadjusted score association with ranked age in
  277 patients from Spearman correlations before and after controlling
  for G-CIMP in 275 patients with both variables.
- `methylation_program_contrast.csv` describes the two selected factors
  for each method and seed. The second factor requires methylation class
  adjusted R² ≥ 0.40 and G-CIMP and IDH1 adjusted R² each < 0.10. The
  separate flag `orthogonal` records a second pattern with |r| ≤ 0.10.
  Figure 4 reports strength and |r| over seeds that detected the pattern,
  using sample standard deviations.
- `loading_matches.csv` records the closest expression-loading match in
  each of the 24 other seeds for every reference factor. Each search
  maximizes the absolute cosine independently. Table C.13 uses sample
  standard deviations and counts matches with absolute cosine ≥ 0.8.
- `all_factor_pairs.csv` contains the 351 score correlations and loading
  similarities. `factor15_genes.csv` and `boxplots.csv` provide loading
  ranks and group summaries. `convergence.csv` gives the initial ELBO
  and each saved 250-sweep checkpoint across all 25 primary CLING fits.

The [controlled exporter](../../../../../studies/gbm/export_controlled.py)
selects aggregate fields only. No individual scores or sample identifiers
are included.
