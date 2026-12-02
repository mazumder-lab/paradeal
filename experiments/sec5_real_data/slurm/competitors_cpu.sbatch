#!/bin/bash
# scikit-learn / skglm, one CPU core (needs the glmnet run of the same grid). One line
# "lib dataset G" of $LIST per array task:
#   LIST=experiments/sec5_real_data/slurm/lists/cpu_full.txt sbatch --array=0-35 experiments/sec5_real_data/slurm/competitors_cpu.sbatch
#SBATCH -J pd5_cpu
# Submit from the repository root after `mkdir -p .slurm_logs` (the log directory must exist
# before the job starts); choose the partition with `sbatch -p <partition>`.
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o .slurm_logs/sec5_cpu_%A_%a.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/experiments/sec5_real_data/slurm/env.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
read lib ds G < <(sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p" ${LIST:?})
echo "run: $lib $ds $G  cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
python3 -u $S5/competitors/cpu_enet.py $lib $ds $G
echo DONE_JOB
