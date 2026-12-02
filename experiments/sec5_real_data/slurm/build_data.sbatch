#!/bin/bash
# Download the raw data and build the six datasets (CPU, about 1 h; Diabetes needs about 40 GB).
#   sbatch experiments/sec5_real_data/slurm/build_data.sbatch [names ...]
# Env: PARADEAL_DATA (output dir, default <repo>/data), PARADEAL_RAW (default $PARADEAL_DATA/raw).
# Names (default all six): airquality crime diabetes crime_poly nhanes weather.
#SBATCH -J pd_build
# Submit from the repository root after `mkdir -p .slurm_logs` (the log directory must exist
# before the job starts); choose the partition with `sbatch -p <partition>`.
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o .slurm_logs/build_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
REPO=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$REPO"
export PARADEAL_DATA=${PARADEAL_DATA:-$REPO/data}
export PARADEAL_RAW=${PARADEAL_RAW:-$PARADEAL_DATA/raw}
export OMP_NUM_THREADS=8
E=experiments/sec5_real_data/datasets
echo "host: $(hostname)  data: $PARADEAL_DATA  raw: $PARADEAL_RAW"
bash $E/download.sh "$PARADEAL_RAW"
python3 -u $E/build_datasets.py "$@"
echo DONE_JOB
