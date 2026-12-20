# Refit the simulations

Run from `reproducibility/`. To verify the design and run small numerical tests in the [manuscript environment](../../../../../README.md#setup-and-verification), use

```bash
study=workflows/studies/simulations/controlled
python -I -B "$study/refit/run.py" --check
python -I -B "$study/refit/selftest.py"
```

## Run one block

For full fits, follow the [workflow setup](../../../../README.md#setup) and configure [paths.env](../../../../../paths.env.example). The [environment files](../../../../../environments/) pin the [recorded fitting versions](../software-versions.csv) by method. The rendering constraints apply only to the manuscript environment. MOJITOO needs R with Matrix and fda, and `MOJITOO_UPSTREAM` pointing to the verified checkout. Set `CLING_RSCRIPT` if Rscript is outside PATH.

```bash
set -a
source paths.env
set +a
study=workflows/studies/simulations/controlled
py="$CLING_CONDA_ENVS/cling/bin/python"
export MUVI_PYTHON="$CLING_CONDA_ENVS/cling-muvi/bin/python"
export MULTIGRATE_PYTHON="$CLING_CONDA_ENVS/cling-multigrate/bin/python"
root="$CLING_WORK/simulations"
"$py" -I -B "$study/refit/run.py" --block B13-00 --output "$root"
```

Use a fresh shared directory outside the repository. Run the last command once per [schedule row](schedule.csv), substituting its block ID. For each [setting](conditions.json), assign the 25 seeds to distinct Linux hosts of the same CPU model. Allocate four physical cores on one socket per block without overlap. Reference jobs used Intel Xeon Gold 6248R CPUs and 32 GiB. The runner calibrates before and after each block and fits methods sequentially in the recorded order.

- For a local trial, add `--methods pca --unbound` and use a separate root. This skips affinity and RSS sampling. Collect with `--collect --partial` to produce `partial-attempts.csv`.
- [Generation](design.py) uses two BLAS threads. The default accepts rounding differences if all inputs match at six decimals and support masks match exactly. Use `--require-exact` for byte-identical views and planted scores. Fits use full precision.

## Collect and verify

After all 1,000 blocks finish, collect the [7,850 attempts](../README.md#which-runs-count) and recompute retention. The optional replay verifies saved arrays, scores, stopping decisions and resource logs. Increase `--workers` if memory permits.

```bash
"$py" -I -B "$study/refit/run.py" --collect --output "$root"
"$py" -I -B "$study/retention.py" "$root"
"$py" -I -B "$study/refit/replay.py" "$root"
```

Render into an unused directory with the manuscript environment.

```bash
python -m workflows.studies.simulations.controlled --input "$root" --output "$root/rendered"
```

## Protocol

[Settings](models.json) and [adapters](comparators.py) specify each model. CLING, its ablations, MOFA, MuVI and PCA retain columns explaining at least 1% of variance in any view, with a minimum of one. [MOJITOO](../../../../analysis/official_mojitoo.R) uses 30 seeded PCs per view and its own BH selection at 0.05. Multigrate retains all 30 coordinates.

CLING and both ablations start with 30 columns, check stability every 250 sweeps and decide every 2,000. Seven primary CLING and 12 CLING-ARD fits exhausted 48,000 sweeps without qualifying. All primary CLING-MGP fits qualified. `qualified_at_cap` indicates success on the last sweep. CLING-MGP changes both local and global priors relative to linear CLING.

`fit_seconds` covers setup, fitting, stopping, extraction and selection, including PCA, interchange and R startup for MOJITOO. Initial imports, input loading, evaluation and saving are excluded. `peak_MiB` samples summed worker and child RSS about every 10 ms. Shared pages may count twice and short peaks may be missed. Hardware and library versions can affect results and runtime.
