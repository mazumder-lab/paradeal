# Experiments

Scripts that compute the experimental tables and figures of the main text of the paper, Deng and Mazumder, **ParaDeAl: Parallel Descent Algorithms for Sparse Statistics** ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529)). Each folder has a README with the commands, a `--quick` version that runs in minutes, and a Slurm template.

| folder | what it computes | in the paper |
|---|---|---|
| [`sec4_1_parallelism`](sec4_1_parallelism) | all configurations at once versus one at a time, on GPU and CPU; the same workloads on different GPUs | Section 4.1, Tables 2 and 3 |
| [`sec4_2_dynamic_shrinking`](sec4_2_dynamic_shrinking) | dynamic shrinking versus running every configuration until the slowest finishes | Section 4.2, Table 4 |
| [`sec4_3_memory_tradeoff`](sec4_3_memory_tradeoff) | the three memory strategies for value modification | Section 4.3, Table 5 |
| [`sec4_4_active_set`](sec4_4_active_set) | time and objective with and without the active set, up to a million features | Section 4.4, Table 6 and Figure 4 |
| [`sec5_real_data`](sec5_real_data) | ParaDeAl versus L0Learn, glmnet, scikit-learn, and skglm on six real datasets, and building those datasets | Section 5, Tables 8 and 9 |

**Running them.** Run every command from the repository root. The `.sbatch` files are templates for a Slurm cluster: choose your partition when submitting (`sbatch -p <partition> ...`), and create the log folder first (`mkdir -p .slurm_logs`). Without Slurm, run the Python commands given in each README directly. `pip install -e ".[experiments]"` installs the extra Python packages they use.

**Outputs.** Every script writes to a `results/` folder next to it, and the Section 5 datasets go to `data/` at the repository root. Neither is stored in the repository.
