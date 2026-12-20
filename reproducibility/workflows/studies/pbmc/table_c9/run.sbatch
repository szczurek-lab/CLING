#!/bin/bash
#SBATCH --job-name=pbmc-paired
#SBATCH --array=0-24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --distribution=block:block
#SBATCH --mem=16G
#SBATCH --time=07:00:00
#SBATCH --output=logs/paired-%A_%a.log
#SBATCH --error=logs/paired-%A_%a.err
# One complete, sequential, position-balanced block per Slurm allocation.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH
: "${CLING_WORK:?}" "${CLING_CONDA_ENVS:?}" "${MOJITOO_UPSTREAM:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export MPLCONFIGDIR="$CLING_WORK/pbmc_native/blocks/mpl-$SLURM_JOB_ID"
"$CLING_CONDA_ENVS/cling/bin/python" -I -B -u block.py "$SLURM_ARRAY_TASK_ID"
