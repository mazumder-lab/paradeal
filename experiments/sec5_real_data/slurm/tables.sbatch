#!/bin/bash
# Tables 9 and 15 of the paper (res_hard, res_soft) and their panel (b) figures, from the scored runs.
#   sbatch experiments/sec5_real_data/slurm/tables.sbatch [make_tables.py options]
#SBATCH -J pd5_tab
# Submit from the repository root after `mkdir -p .slurm_logs` (the log directory must exist
# before the job starts); choose the partition with `sbatch -p <partition>`.
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o .slurm_logs/sec5_tables_%j.log
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/experiments/sec5_real_data/slurm/env.sh"
python3 -u $S5/make_tables.py "$@"
[ -f $PARADEAL_RESULTS/tables/res_hard.json ] && python3 -u $S5/make_figure.py --table hard
[ -f $PARADEAL_RESULTS/tables/res_soft.json ] && python3 -u $S5/make_figure.py --table soft
echo DONE_JOB
