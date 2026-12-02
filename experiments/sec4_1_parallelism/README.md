# Section 4.1: Parallel versus one-at-a-time solving

These scripts compute Tables 2 and 3 of the paper ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529), Section 4.1): the time to run support selection on 3,125 configurations, on a GPU or a CPU, either all at once (ParaDeAl) or one configuration at a time (Table 2), and the same workloads, plus the Communities and Crime 30 x 30 grids, on different GPU types (Table 3).

## How to run

Run from the repository root. With Python on a GPU machine:

```bash
python experiments/sec4_1_parallelism/four_way.py                 # Table 2 (about 45 minutes)
python experiments/sec4_1_parallelism/make_table_four_way.py
python experiments/sec4_1_parallelism/gpu_types.py --crime-data data/crime.pt   # Table 3, once per GPU type
python experiments/sec4_1_parallelism/make_table_gpu_types.py
```

Add `--quick` to `four_way.py`, `gpu_types.py`, and `make_table_gpu_types.py` (and use `make_table_four_way.py --tag zeros_quick`) for a small version that runs in a few minutes. `--help` lists the other options, such as `--arms`, `--grid`, `--threads`, and `--outdir`.

With Slurm, using the template `run.sbatch` (the first argument chooses the table; choose the GPU type with `--gres=gpu:<type>:1`):

```bash
mkdir -p .slurm_logs
sbatch -p <partition> experiments/sec4_1_parallelism/run.sbatch four_way
sbatch -p <partition> experiments/sec4_1_parallelism/run.sbatch gpu_types data/crime.pt
sbatch -p <partition> -t 00:30:00 experiments/sec4_1_parallelism/run.sbatch quick
```

The Crime data file `data/crime.pt` is built by the Section 5 data scripts (see [`../sec5_real_data`](../sec5_real_data)); in `--quick` mode a synthetic stand-in replaces it if it is missing.

## Outputs

All files go to `results/` in this folder (`--quick` runs add `_quick` to the names):

- `four_way_<tag>.json` and `four_way_<tag>_objectives.csv`: times of every arm, and the objective and support of every configuration.
- `four_way_<tag>_table.txt`: Table 2, as printed by `make_table_four_way.py`.
- `gpu_types_<gpu>.json` and `gpu_types_<gpu>_objectives.csv`: times and peak memory of every workload on one GPU type.
- `gpu_types_table.txt`: Table 3, as printed by `make_table_gpu_types.py`.
