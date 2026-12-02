#!/bin/bash
# Section 4.4 benchmark on one GPU, then Table 6 and Figure 4 from everything in results/.
# Submit from the repository root after `mkdir -p .slurm_logs`; the arguments go to as_benchmark.py:
#   sbatch -p <partition> experiments/sec4_4_active_set/run.sbatch --p 100000
#   sbatch -p <partition> --array=0-4 experiments/sec4_4_active_set/run.sbatch table6   # the five runs behind Table 6
#   sbatch -p <partition> -t 00:20:00 experiments/sec4_4_active_set/run.sbatch --quick
# The paper used one NVIDIA L40S.
#SBATCH -J pd44
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o .slurm_logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -d paradeal ] || { echo "submit from the repository root"; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python3}
echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)  cpus: ${SLURM_CPUS_PER_TASK:-?}"
D=experiments/sec4_4_active_set
ARGS=("$@")
if [ "${1:-}" = table6 ]; then
  RUNS=("--p 100000" "--p 300000" "--p 300000 --k 250 500" "--p 1000000" "--p 1000000 --k 250 500")
  read -r -a ARGS <<< "${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}"
fi
$PY -u $D/as_benchmark.py "${ARGS[@]}"
if [[ " ${ARGS[*]} " == *" --quick "* ]]; then Q=--quick; else Q=""; fi
$PY -u $D/make_table.py $Q
$PY -u $D/make_figure.py $Q
echo DONE_JOB
