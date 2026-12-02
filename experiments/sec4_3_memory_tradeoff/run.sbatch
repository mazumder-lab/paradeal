#!/bin/bash
# Section 4.3, Table 5: both setups, then the table (about 15 minutes on one GPU):
#   sbatch -p <partition> experiments/sec4_3_memory_tradeoff/run.sbatch            # setups A and B
#   sbatch -p <partition> -t 00:20:00 experiments/sec4_3_memory_tradeoff/run.sbatch --quick
# Submit from the repository root after `mkdir -p .slurm_logs`. The paper used one NVIDIA L40S.
#SBATCH -J pd_cmtp
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o .slurm_logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -d paradeal ] || { echo "submit from the repository root"; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python3}
D=experiments/sec4_3_memory_tradeoff
echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo none)  args: $*"
for S in A B; do
  $PY -u $D/cmtp_benchmark.py --setup $S "$@"
done
$PY -u $D/make_table.py "$@"
echo DONE_JOB
