#!/bin/bash
#SBATCH --job-name=scnmt-paired
#SBATCH --array=0-24
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --distribution=block:block
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/paired-%A_%a.log
#SBATCH --error=logs/paired-%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH
: "${CLING_CONDA_ENVS:?}" "${MOJITOO_UPSTREAM:?}"
export SCNMT_RUN="${SCNMT_RUN:-${CLING_WORK:?}/scnmt_native}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export MPLCONFIGDIR="$SCNMT_RUN/blocks/mpl-$SLURM_JOB_ID"
py="$CLING_CONDA_ENVS/cling/bin/python"
"$py" -I -B -u block.py "$SLURM_ARRAY_TASK_ID"
"$py" -I -B -u collect.py --seed "$SLURM_ARRAY_TASK_ID"
