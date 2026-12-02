#!/bin/bash
# L0Learn / glmnet, one CPU core. One line "dataset mode G" of $LIST per array task:
#   LIST=experiments/sec5_real_data/slurm/lists/R_full.txt sbatch --array=0-53 experiments/sec5_real_data/slurm/competitors_R.sbatch
#SBATCH -J pd5_R
# Submit from the repository root after `mkdir -p .slurm_logs` (the log directory must exist
# before the job starts); choose the partition with `sbatch -p <partition>`.
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o .slurm_logs/sec5_R_%A_%a.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/experiments/sec5_real_data/slurm/env.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
read ds mode G < <(sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p" ${LIST:?})
echo "run: $ds $mode $G  cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
Rscript $S5/competitors/baselines.R $ds $mode $G $G
echo DONE_JOB
