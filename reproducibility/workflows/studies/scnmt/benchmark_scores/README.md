# scNMT-seq tables

From `reproducibility/`, check the bundled results in the manuscript environment.

```bash
make Table_2 Table_C7 Table_C8 fit_time_ratios
python -m pytest -q checks/test_scnmt_results.py
```

**Table 2** reports mean ± sample SD over seeds 0–24. Paired two-sided Wilcoxon tests compare the highest mean with six alternatives per outcome. BH correction covers 18 comparisons per three-outcome block. Bold includes the highest mean and competitors with q ≥ 0.05. Stars compare the leader with the highest mean outside this group.

**Table C.7** uses all 1,518 cells for class proportions. **Table C.8** reports matched resources, loading stability and ten scIB scores per fit. Stability averages matched absolute cosines for each of 24 fits relative to the reference. Reference seeds are 24 for CLING and 0 for MOFA, MuVI and PCA.

## New results

After [fitting](../controlled) and [scoring](../scoring), run from `reproducibility/workflows` with the `cling` environment.

```bash
python -I -B studies/scnmt/benchmark_scores/controlled.py
```

The default input is `$SCNMT_RUN` or `$CLING_WORK/scnmt_native`. The exporter checks hashes, matched timings on 25 distinct nodes, fold means, factor associations and loading matches. It writes aggregate CSVs and 54 tests under `<run>/publication/studies`, preserving Table 1 rows in the shared file. Use `--run` and `--output` to select other paths.
