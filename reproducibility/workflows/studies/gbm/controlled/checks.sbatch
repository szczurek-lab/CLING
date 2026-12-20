#!/bin/bash
#SBATCH --job-name=gbm-checks
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/checks-%j.log
#SBATCH --error=logs/checks-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH GBM_CASE
: "${CLING_CONDA_ENVS:?}"
export GBM_RUN="${GBM_RUN:-${CLING_WORK:?}/gbm_controlled}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export MPLCONFIGDIR="$GBM_RUN/blocks/mpl-$SLURM_JOB_ID"
py="$CLING_CONDA_ENVS/cling/bin/python"
case "$1" in
    prepare|outcomes|thresholds)
        "$py" -I -B -u validation.py "$1";;
    training)
        i="${SLURM_ARRAY_TASK_ID:?}"
        methods=(cling mofa muvi pca sofa cling cling cling)
        priors=(primary primary primary primary primary default_alpha strong_delta default_alpha_strong_delta)
        ranks=(15 30)
        method="${methods[i/2]}"
        if [[ "$method" == sofa || "$method" == muvi ]]; then
            py="$CLING_CONDA_ENVS/cling-$method/bin/python"
        fi
        export PATH="$(dirname "$py"):$PATH"
        "$py" -I -B -u validation.py "$method" "${ranks[i%2]}" "${priors[i/2]}";;
    primary|sensitivity|hallmark|secondary)
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        export RAYON_NUM_THREADS=4
        case "$1" in
            hallmark) "$py" -I -B -u hallmark.py;;
            secondary) "$py" -I -B -u hallmark.py "${SLURM_ARRAY_TASK_ID:?}";;
            *) "$py" -I -B -u evaluate.py "$1";;
        esac;;
    *) echo "Choose prepare, training, outcomes, thresholds, primary, sensitivity, hallmark or secondary" >&2
        exit 2;;
esac
