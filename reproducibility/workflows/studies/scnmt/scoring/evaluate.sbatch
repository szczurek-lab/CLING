#!/bin/bash
# Submit from this directory after generating the controlled manifest.
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=scnmt-score
#SBATCH --output=logs/score-%A-%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export RAYON_NUM_THREADS=2 MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
case "${1:-}" in
  score) options=(score --seed "${SLURM_ARRAY_TASK_ID:?submit with --array=0-24}") ;;
  aggregate) options=(aggregate) ;;
  *) echo "Use score (one task per seed) or aggregate (one job)." >&2; exit 2 ;;
esac
"$CLING_CONDA_ENVS/cling/bin/python" -I -B -u evaluate.py "${options[@]}"
