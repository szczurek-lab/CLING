#!/bin/bash
# Submit from enrichment/ with the array option described in README.md.
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:30:00
#SBATCH --output=enrich-%A-%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=2
export MPLCONFIGDIR="${CLING_WORK:?}/pbmc_native/enrichment/mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
py="${CLING_CONDA_ENVS:?}/cling/bin/python"
case "${1:-task}" in
    task) "$py" -I -B -u enrich.py task "${SLURM_ARRAY_TASK_ID:?use --array=0-45}" ;;
    collect) "$py" -I -B -u enrich.py collect ;;
    *) echo "Use task or collect" >&2; exit 2 ;;
esac
