# Section 5: ParaDeAl versus state of the art

These scripts compute Tables 8 and 9 of the paper ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529), Section 5): they build six real datasets, run L0Learn, glmnet, scikit-learn, and skglm on them, run ParaDeAl (`paradeal.fit` with `ParaDeAlConfig.section5(mode)`) on the hyperparameter configurations each competitor chose, and compare runtime, training objective, and test error. The same pipeline also gives Table 15 of Appendix M (the three polynomial datasets).

## How to run

Run everything from the repository root. Each step is a Slurm template in `slurm/`; pass your partition with `sbatch -p <partition>`, and create the log folder first (`mkdir -p .slurm_logs`). Paths are set in `slurm/env.sh`; set `PARADEAL_DATA` (built datasets, default `data/`), `PARADEAL_RESULTS` (outputs, default `results/` in this folder), `R_LIBS_USER` (R library), or `PARADEAL_PYLIB` (an extra Python path) before `sbatch` to change them.

1. **Data** (CPU, 96 GB of memory for Diabetes): `sbatch -p <partition> experiments/sec5_real_data/slurm/build_data.sbatch [names]`. This runs `datasets/download.sh` (about 30 MB, checked against `datasets/raw_sha256.txt`) and `datasets/build_datasets.py`.
2. **L0Learn and glmnet** (one CPU core each): `LIST=experiments/sec5_real_data/slurm/lists/R_full.txt sbatch -p <partition> --array=0-53 experiments/sec5_real_data/slurm/competitors_R.sbatch`.
3. **scikit-learn and skglm** (one CPU core each, after step 2): `LIST=experiments/sec5_real_data/slurm/lists/cpu_full.txt sbatch -p <partition> --array=0-35 experiments/sec5_real_data/slurm/competitors_cpu.sbatch`.
4. **ParaDeAl and scoring** (one GPU each, after steps 2 and 3): `LIST=experiments/sec5_real_data/slurm/lists/gpu_full.txt sbatch -p <partition> --array=0-59 experiments/sec5_real_data/slurm/paradeal_gpu.sbatch`.
5. **Tables and figures** (CPU): `sbatch -p <partition> experiments/sec5_real_data/slurm/tables.sbatch`.

Each line of a job list is one array task, so `--array` can select any subset (for example, one dataset). Without Slurm, the same steps are:

```bash
bash experiments/sec5_real_data/datasets/download.sh
python experiments/sec5_real_data/datasets/build_datasets.py airquality
Rscript experiments/sec5_real_data/competitors/baselines.R airquality L0L1 10 10      # also L0L2, L1L2
python experiments/sec5_real_data/competitors/cpu_enet.py sklearn airquality 10       # also skglm
python experiments/sec5_real_data/run_paradeal.py airquality L0L1 10 --trials 3       # also L0L2, L1L2, L0L1L2
python experiments/sec5_real_data/score.py airquality L0L1 10
python experiments/sec5_real_data/make_tables.py
python experiments/sec5_real_data/make_figure.py --table hard
```

In the L0 modes, the overall accuracy ratios (panel (a) and the "All" column) give the configurations with k > 100 the combined weight of one average support-size bin, as in the paper, so that the large supports of the 100 x 100 grids do not dominate the average.

For a small version (Air Quality, 10 x 10 grid, every mode), run the two competitor commands above for each mode and library, then `run_paradeal.py --quick`, `score.py --quick`, `make_tables.py --quick`, and `make_figure.py --table res_quick`.

**Software.** Install the R packages (R 4.4.0, L0Learn 2.1.0, glmnet 5.0) with `R_LIBS_USER=<dir> Rscript experiments/sec5_real_data/competitors/install_R_packages.R`. The paper used scikit-learn 1.2.2 and skglm 0.3.1; install skglm with `pip install --no-deps skglm==0.3.1`.

## Outputs

All files go to `$PARADEAL_RESULTS` (default `results/` in this folder), except the datasets:

- `data/<name>.pt`, `data/<name>.json`, and the binary files read by R: the built datasets (Table 8 lists their sizes).
- `competitors/`: configurations, coefficients, runtimes, and memory of every competitor run.
- `paradeal/<dataset>_<mode>_<G>x<G>_<variant>.json` and `_coef.npz`: ParaDeAl runtimes, memory, and coefficients.
- `scores/<dataset>_<mode>_<G>x<G>.csv`: objective, test error, and support size of every method, one row per configuration.
- `tables/res_hard.{md,json}` and `tables/res_soft.{md,json}`: Table 9 and Table 15; `tables/res_hard_by_k.png`: panel (b) of Table 9 as a figure.
