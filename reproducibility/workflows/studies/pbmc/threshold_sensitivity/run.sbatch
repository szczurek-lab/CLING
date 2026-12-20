#!/bin/bash
# Submit from threshold_sensitivity/ after the 25 paired PBMC blocks.
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=threshold-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"${CLING_CONDA_ENVS:?}/cling/bin/python" -I -B -u score.py run "$@"
