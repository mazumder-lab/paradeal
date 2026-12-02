# Section 4.4: Benefits of the active set

These scripts compute Table 6 and Figure 4 of the paper ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529), Section 4.4): the time and objective of support selection with and without the active set, for n = 1,000 and p from 100,000 to 1,000,000 features, with five starting points solved in parallel.

## How to run

Run from the repository root on a GPU machine. With Python:

```bash
python experiments/sec4_4_active_set/as_benchmark.py --p 100000
python experiments/sec4_4_active_set/as_benchmark.py --p 300000
python experiments/sec4_4_active_set/as_benchmark.py --p 300000 --k 250 500
python experiments/sec4_4_active_set/as_benchmark.py --p 1000000
python experiments/sec4_4_active_set/as_benchmark.py --p 1000000 --k 250 500
python experiments/sec4_4_active_set/make_table.py
python experiments/sec4_4_active_set/make_figure.py
```

For a small version that runs in a few minutes, run `as_benchmark.py --quick`, then `make_table.py --quick` and `make_figure.py --quick`. `--help` lists the other options.

With Slurm, using the template `run.sbatch` (one benchmark run, then the table and figure from everything in `results/`):

```bash
mkdir -p .slurm_logs
sbatch -p <partition> --array=0-4 experiments/sec4_4_active_set/run.sbatch table6   # the five runs above
sbatch -p <partition> experiments/sec4_4_active_set/run.sbatch --p 100000          # one run
sbatch -p <partition> -t 00:20:00 experiments/sec4_4_active_set/run.sbatch --quick
```

## Outputs

All files go to `results/` in this folder (`--quick` runs add `_quick` to the names):

- `as_p<p>[...].json`: per seed, k, and active set size, the times, update counts, and objectives.
- `table_as_main.csv` and `table_as_main.tex`: Table 6, also printed to the screen.
- `as_runtime_vs_objective.png` and `.pdf`: Figure 4.
