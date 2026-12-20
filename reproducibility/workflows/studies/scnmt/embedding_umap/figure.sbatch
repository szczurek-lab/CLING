#!/bin/bash
# Submit from this directory after aggregating the controlled scNMT-seq scores.
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/figure-%j.out
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export JAX_PLATFORMS=cpu RAYON_NUM_THREADS=2 MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE
scratch=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
export MPLCONFIGDIR="$scratch/mpl-$SLURM_JOB_ID" NUMBA_CACHE_DIR="$scratch/numba-$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
"$CLING_CONDA_ENVS/cling-multigrate/bin/python" -I -B umap_figure.py "$@"
