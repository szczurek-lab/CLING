#!/bin/bash
#SBATCH --job-name=pbmc-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:30:00
#SBATCH --output=logs/eval-%j.log
#SBATCH --error=logs/eval-%j.err
# Submit from table_c9, after run.sbatch. See README.md for dependencies.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH
: "${CLING_WORK:?}" "${CLING_CONDA_ENVS:?}" "${MOJITOO_UPSTREAM:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export RAYON_NUM_THREADS=2 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE JAX_PLATFORMS=cpu
root="$CLING_WORK/pbmc_native"
export MPLCONFIGDIR="$root/blocks/mpl-$SLURM_JOB_ID"
py="$CLING_CONDA_ENVS/cling/bin/python"
case "$1" in
    score)
        seed=$SLURM_ARRAY_TASK_ID
        "$py" -I -B -u collect.py "$seed"
        "$py" -I -B -u aggregate.py score "$root/m-$seed.csv" "$root/scores" --seed "$seed"
        ;;
    aggregate)
        "$py" -I -B -u collect.py
        "$py" -I -B -u aggregate.py aggregate "$root/manifest.csv" "$root/scores" "$root/report"
        "$py" -I -B -u summarize.py --from-run "$root" --directory "$root/summary"
        ;;
    *) echo "Expected score or aggregate" >&2; exit 2 ;;
esac
