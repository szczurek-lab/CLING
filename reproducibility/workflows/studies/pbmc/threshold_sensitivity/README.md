# PBMC factor retention | Appendix D.2 and Table D.16

Run `python score.py verify` here in the manuscript environment. This checks 150 summaries against `counts.json` using aggregate confusion matrices, fold checksums and sums of squares. Rows index reference classes and columns index predictions, both in the order of `types.csv`.

## New evaluation

Complete the [25 paired fits](../table_c9). With `paths.env` loaded, run `sbatch run.sbatch` from this directory or `"$CLING_CONDA_ENVS/cling/bin/python" -I -B score.py run` on a compute host. Outputs go to a new `$CLING_WORK/pbmc_native/threshold_sensitivity` directory. Pass `--results PATH` to run or verify another directory.

- Replay stopping and select coordinates meeting each variance threshold in either assay. The zero cutoff retains all 30. Indices are zero-based before filtering.
- Use five stratified folds (seed 0) across all fits and cutoffs, training-fold standardization and balanced logistic regression on full-cohort embeddings.
- Pool out-of-fold counts per fit, then average per-class recall over 25 fits. Balanced accuracy averages seven recalls. Precision uses pooled true positives divided by pooled predicted counts.
- Fit least squares with an intercept. Total explained variance pools residual and total sums of squares across assays before computing R². Identical factor subsets share an evaluation.
