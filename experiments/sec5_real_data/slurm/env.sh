# Sourced by every Slurm script of experiments/sec5_real_data.
# Override any of these in the environment before sbatch.
#   PARADEAL_DATA     built datasets                       (default <repo>/data)
#   PARADEAL_RESULTS  outputs                              (default experiments/sec5_real_data/results)
#   R_BIN_DIR         directory with Rscript (R 4.4.0); leave unset if Rscript is already on PATH
#   R_LIBS_USER       R library with L0Learn 2.1.0, glmnet 5.0, jsonlite (competitors/install_R_packages.R)
#   PARADEAL_PYLIB    extra Python path, e.g. a `pip install --target` dir with skglm==0.3.1
REPO=${REPO:-$(cd "${SLURM_SUBMIT_DIR:-$PWD}" && git rev-parse --show-toplevel 2>/dev/null || echo "${SLURM_SUBMIT_DIR:-$PWD}")}
cd "$REPO"
export PARADEAL_DATA=${PARADEAL_DATA:-$REPO/data}
export PARADEAL_RESULTS=${PARADEAL_RESULTS:-$REPO/experiments/sec5_real_data/results}
export R_LIBS_USER=${R_LIBS_USER:-$HOME/R/paradeal-lib}
# If R 4.4.0 is provided as an environment module, load it here (module load ...).
if [ -n "${R_BIN_DIR:-}" ]; then export PATH=$R_BIN_DIR:$PATH; fi
export PYTHONPATH=$REPO${PARADEAL_PYLIB:+:$PARADEAL_PYLIB}${PYTHONPATH:+:$PYTHONPATH}
S5=$REPO/experiments/sec5_real_data
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-}  data: $PARADEAL_DATA  results: $PARADEAL_RESULTS"
