#!/bin/bash
# Section 4.1 on one GPU node. Submit from the repository root after `mkdir -p .slurm_logs`:
#   sbatch -p <partition> experiments/sec4_1_parallelism/run.sbatch four_way [grid]       # Table 2 (about 45 minutes)
#   sbatch -p <partition> experiments/sec4_1_parallelism/run.sbatch gpu_types [crime.pt]  # Table 3, one job per GPU type
#   sbatch -p <partition> -t 00:30:00 experiments/sec4_1_parallelism/run.sbatch quick     # every script, small problems
# Choose the GPU type with --gres=gpu:<type>:1. The paper used one NVIDIA L40S and 16 CPU threads.
#SBATCH -J pd41
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o .slurm_logs/%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -d paradeal ] || { echo "submit from the repository root"; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python3}
echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none)  cpus: ${SLURM_CPUS_PER_TASK:-?}"
E=experiments/sec4_1_parallelism
case "${1:-four_way}" in
  four_way)
    GRID=${2:-zeros}
    $PY -u $E/four_way.py --grid "$GRID" --threads "${SLURM_CPUS_PER_TASK:-16}"
    $PY -u $E/make_table_four_way.py --tag "$GRID" ;;
  gpu_types)
    $PY -u $E/gpu_types.py ${2:+--crime-data "$2"}
    $PY -u $E/make_table_gpu_types.py ;;
  quick)
    $PY -u $E/four_way.py --quick --threads 4 --arms gpu_parallel,gpu_iterative,cpu_parallel,cpu_iterative,package_gpu,package_cpu
    $PY -u $E/make_table_four_way.py --tag zeros_quick
    $PY -u $E/gpu_types.py --quick
    $PY -u $E/make_table_gpu_types.py --quick ;;
  *) echo "first argument: four_way, gpu_types, or quick"; exit 1 ;;
esac
echo DONE_JOB
