#!/bin/bash
# ParaDeAl on one GPU, then scoring. One line "dataset mode G [variants ...]" of $LIST per task
# (needs the competitor runs of that grid; sklearn/skglm are scored if present):
#   LIST=experiments/sec5_real_data/slurm/lists/gpu_full.txt sbatch --array=0-59 experiments/sec5_real_data/slurm/paradeal_gpu.sbatch
#SBATCH -J pd5_gpu
# Submit from the repository root after `mkdir -p .slurm_logs` (the log directory must exist
# before the job starts); choose the partition with `sbatch -p <partition>`. The paper ran
# ParaDeAl on one NVIDIA L40S (48 GB) and each competitor on a single CPU core (Appendix J).
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o .slurm_logs/sec5_gpu_%A_%a.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/experiments/sec5_real_data/slurm/env.sh"
read ds mode G variants < <(sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p" ${LIST:?})
echo "run: $ds $mode $G ${variants:-default}  gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python3 -u $S5/run_paradeal.py $ds $mode $G --trials ${TRIALS:-3} ${variants:+--variants $variants}
python3 -u $S5/score.py $ds $mode $G
echo DONE_JOB
