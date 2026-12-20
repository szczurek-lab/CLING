# Controlled GBM study

Keep all raw inputs, prepared data, fits and intermediate outputs outside
the checkout. Only aggregate results are exported.

## Prepare the study

Set up `cling`, `cling-muvi` and `cling-sofa` as described in the
[workflow guide](../../../README.md). Copy the [settings template](../../../../paths.env.example)
to `reproducibility/paths.env` and set your paths. Obtain the human Hallmark
symbols GMT file under the MSigDB terms. Start at the repository root in
the `cling` environment.

```bash
umask 077
set -a
source reproducibility/paths.env
set +a
export GBM_RUN="$CLING_WORK/gbm_controlled"
export GBM_RAW="$GBM_RUN/raw"
export GBM_DATA="$GBM_RUN/processed"
export GBM_GMT="$CLING_WORK/h.all.v2024.1.Hs.symbols.gmt"
cd reproducibility/workflows
python analysis/gbm_download.py --output "$GBM_RAW"
python benchmarks/real_gbm/01_prepare_gbm.py --expr affymetrix --meth hm27 \
    --raw-dir "$GBM_RAW/gbm_tcga" --out-dir "$GBM_DATA"
python benchmarks/real_gbm/02_labels_gbm.py --raw-dir "$GBM_RAW" \
    --out-dir "$GBM_DATA" --covariates "$GBM_DATA/covariates.tsv"
cd studies/gbm/controlled
mkdir -p logs
```

The workflow verifies six source files against pinned SHA-256 digests, then
checks the 278-patient cohort and its two 5,000-feature views. The reference
environment used Python 3.11, NumPy 2.0.2, pandas 2.3.3, SciPy 1.17.1,
scikit-learn 1.8.0, mofapy2 0.7.4, lifelines 0.30.3 and GSEApy 1.2.1.
The MuVI worker used MuVI 0.2.2, NumPy 2.4.6 and Torch 2.10.0. The SOFA
worker used biosofa 0.7.5, NumPy 1.26.4 and Torch 1.13.1.

## Fit the 25 primary seed blocks

Use Linux and Slurm with CPU affinity. Set `GBM_NODE_FILE` to a list of
25 distinct nodes, one per line in seed order. The study used Xeon Gold
6248R nodes. For other hardware, set `GBM_CPU` to the expected CPU model.
Pass site-specific constraints to `sbatch` when needed. Each block runs all five methods sequentially on four
physical cores, with balanced execution order.

```bash
mapfile -t nodes < "${GBM_NODE_FILE:?}"
test "${#nodes[@]}" -eq 25 && test "$(printf '%s\n' "${nodes[@]}" | sort -u | wc -l)" -eq 25 || exit 1
for seed in {0..24}; do
    sbatch --array="$seed" --nodelist="${nodes[$seed]}" fit.sbatch gbm
done
```

After all 25 blocks succeed, collect and score the fits.

```bash
GBM_CASE=gbm python -I -B collect.py
sbatch checks.sbatch primary
sbatch checks.sbatch hallmark
```

Timing covers method setup through embedding extraction on prepared
in-memory views. Peak memory sums worker and descendant RSS sampled
approximately every 10 ms. Shared pages may be counted twice.

The [settings](../../../benchmarks/real_gbm/configs/methods.yaml) start
with 30 factors. Retention uses at least 1% explained variance in any view.
The reference fit has the highest final CLING ELBO (seed 6, 27 retained
factors). Check factor ordering before reusing the reference figures if
a new fit wins. Classifier scores in Table C.10 use full-cohort embeddings
with cross-validation of the classifier. Panel B selects factors within
each training fold.

After both scoring jobs finish, run `sbatch --array=0-25 checks.sbatch secondary`.
Tasks 0–24 use 10,000 Hallmark permutations per fit with seed 6. Task 25
checks the reference factor at 100,000 permutations.

## Sensitivity and validation

Submit the eight additional CLING settings on seeds 0–9. These fits are outside the paired runtime study.

```bash
for setting in K50 K75 e103 e105 e111 e147 e210 e310; do
    sbatch --array=0-9 fit.sbatch "$setting"
done
```

After the 80 fits and the primary collection finish, run

```bash
for setting in K50 K75 e103 e105 e111 e147 e210 e310; do
    GBM_CASE="$setting" python -I -B collect.py
done
sbatch checks.sbatch sensitivity
```

For patient-disjoint validation, submit each step **only after the preceding step succeeds**.

```bash
sbatch checks.sbatch prepare
sbatch --array=0-15 checks.sbatch training
sbatch checks.sbatch outcomes
sbatch checks.sbatch thresholds
```

At seed 1701, the cohort splits into 194 training, 42 validation and 42
test patients, with 80 distinct HM450 patients added for platform testing.
Masked validation MSE selects ranks and priors before molecular testing.
Table C.14 uses the benchmark prior. Table D.17 varies retention on the
frozen training fit and reprojects using the available features.

## Export and plots

When every job succeeds, follow the [export and rendering instructions](../README.md).
Keep `GBM_RUN` and `GBM_DATA` set for the three protected figures.
