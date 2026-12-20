# PBMC solver and stopping criterion

`fit_pbmc(data, seed)` calls `cling.fit` with `convergence_mode="stability"` on aligned, standardized `atac` and `rna` matrices. Seeded PCA initializes 30 factors. Global increments use Gamma(3, 1) in shape–rate notation, local shape and rate multiplier are 0.1, the auxiliary prior is Gamma(0.5, 1), and the noise prior is Gamma(0.001, 0.001). All factors participate throughout training. The final embedding retains factors explaining at least 1% in either assay.

## Complete-data updates

The [compact solver](../../../../../src/cling/inference/gram.py) supports complete centered data with one group, no score-level ARD and more samples than features plus factors. With data Y, initial scores Z₀, loading means W and expected diagonal noise precision T, write

    B = [Y  Z₀]        H = BᵀB        Z = BC        C₀ = [0; I]
    C_new U = [TW; 0] − C_old L.

L and U use the strict lower and upper triangles of WᵀTW. The diagonal of U contains the full posterior precisions including loading uncertainty. The first D rows of HC give YᵀZ for D features and CᵀHC gives ZᵀZ. The solve requires no inverse of H.

## Stopping

A checkpoint occurs every 250 sweeps. Write M for the number of observed
scalar measurements across both views and L for the ELBO. Each comparison
with the preceding checkpoint must satisfy all of the following.

- The raw 1% retention mask is nonempty and unchanged, including factor
  indices. Every retained score and loading vector has a defined direction.
- The absolute change in L divided by 250M is below 5 × 10⁻⁷. Decreases
  exceeding max(10⁻¹⁰ M, 128 ε |L_previous|) fail, where ε is the
  double-precision machine epsilon.
- Jointly align retained score and stacked loading columns by maximizing the
  total absolute sum of their two cosines under one-to-one assignment.
  Apply the sign of each matched sum to both cosines. Record the worst
  angular displacement for scores and for loadings separately. Also record
  the Frobenius norms of the full and retained reconstruction changes,
  each divided by the norm of Y.

Within each non-overlapping 2,000-sweep block, all eight comparisons must be
valid. The first block lacks an initial comparison and cannot pass. Sum
each of the four movement measures separately in each 1,000-sweep half.
Both angular sums must be at most arccos(0.9999) and both reconstruction
sums must be at most 0.001 in each half.

Stop after three consecutive passing blocks or at a passing block that
also meets the following early-exit conditions. Let a and b be the larger
of the two angular sums in the first and second halves, respectively.

- b ≤ 0.1 arccos(0.9999), and either b ≤ a/2 or b < 10⁻⁶ radians.
- The absolute net change in L over the last 1,000 sweeps divided by
  1,000M is below 10⁻⁸.

Reaching the 48,000-sweep limit without qualifying returns `reason="cap"`.
A qualifying stop indicates empirical stability at the checkpoints.
It provides no guarantee of global optimality.

## Verification

Run the tests from the repository root with the testing extra installed.

```sh
PYTHONPATH=src python -m pytest -q reproducibility/workflows/studies/pbmc/solver
```

These compare 500 compact and ordinary sweeps on synthetic data and replay 1,600 saved checkpoints across 25 fits. The [monitor](../../../../../src/cling/inference/monitor.py) checks alignment, movement and the stopping decision. To export checkpoints after a fresh run, use

```sh
python reproducibility/workflows/studies/pbmc/solver/export_checkpoints.py \
    "$CLING_WORK/pbmc_native/runs" "$CLING_WORK/pbmc_native/checkpoints.csv"
```
