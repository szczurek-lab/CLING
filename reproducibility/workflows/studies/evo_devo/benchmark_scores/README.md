# Evo-Devo scoring and export

From `reproducibility/`, check the bundled results with the manuscript environment.

```bash
make Table_1 Table_C4 Table_C5 Table_C6 fit_time_ratios
python -m pytest -q checks/test_evo_scores.py
```

- **Table 1** averages five test-fold scores per seed, then reports mean ± sample SD across 25 seeds. A 300-tree forest predicts stage (R²) and species (macro-F1) from full-cohort embeddings using matched folds.
- **Table C.4** summarizes species and stage coverage. **Table C.5** reports timing, memory and mean reconstruction R² across organs. Linear fits use all 30 coordinates and loadings. Native embeddings use least squares on centered views without an intercept.
- **Table C.6** and Figure C.8 use the maximum-ELBO CLING fit and the fit nearest the median maximum absolute stage correlation for each comparator. Ties use the lowest seed. Select and orient one factor by pooled Spearman correlation, then retain its sign within species.

## New fits

Complete [fitting and verification](../controlled). With the same settings and `cling` active, run from this directory.

```bash
mkdir -p logs
job=$(sbatch --parsable --array=0-24 evaluate.sbatch score)
sbatch --dependency=afterok:${job%%;*} evaluate.sbatch aggregate
```

Alternatively, on a compute host run the following.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -I -B evaluate.py score
python -I -B evaluate.py aggregate
```

After aggregation, export the tables and Figures C.7–C.10. The scorer checks hashes and masks and applies one BH correction across stage and species for all retained CLING factors in the representative fit.

```bash
run="${EVO_RUN:-$CLING_WORK/evo_native}"
python -I -B controlled.py --run "$run"
python ../factor_concentration/factor_concentration.py \
    --evaluation "$run/evaluation" --output-dir "$run/publication/studies/evo_devo/factor_concentration"
```

The exporter requires 25 distinct nodes and matched folds. It preserves Table 2 rows when writing the shared file under `<run>/publication/studies`. Keep the underlying evaluations private.
