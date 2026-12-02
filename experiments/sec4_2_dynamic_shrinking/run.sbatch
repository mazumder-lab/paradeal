#!/bin/bash
# Section 4.2 shrink-factor sweep and table on one GPU. Submit from the repository root after `mkdir -p .slurm_logs`:
#   sbatch -p <partition> experiments/sec4_2_dynamic_shrinking/run.sbatch 7 1000 10000    # Table 4 (about 1 hour)
#   sbatch -p <partition> experiments/sec4_2_dynamic_shrinking/run.sbatch 5 1000 20000    # repeated sweep (about 40 minutes)
#   sbatch -p <partition> -t 00:20:00 experiments/sec4_2_dynamic_shrinking/run.sbatch quick
# Arguments: AXIS N P [ARMS], with ARMS "all" (default) or a comma list such as flag,0.99,1.
# The paper used one NVIDIA L40S.
#SBATCH -J pd42
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o .slurm_logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -d paradeal ] || { echo "submit from the repository root"; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python3}
echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)  cpus: ${SLURM_CPUS_PER_TASK:-?}"
cd experiments/sec4_2_dynamic_shrinking
if [ "${1:-}" = quick ]; then
  $PY -u bench_sweep.py --quick
  $PY -u make_table.py --quick
else
  AXIS=${1:-7}; N=${2:-1000}; P=${3:-10000}; ARMS=${4:-all}
  $PY -u bench_sweep.py --axis "$AXIS" --n "$N" --p "$P" --arms "$ARMS"
  $PY -u make_table.py --sweep "results/sweep_axis${AXIS}_p${P}.json"
fi
echo DONE_JOB
