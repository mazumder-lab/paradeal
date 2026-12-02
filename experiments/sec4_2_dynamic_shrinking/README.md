# Section 4.2: Dynamic shrinking versus the flag approach

These scripts compute Table 4 of the paper ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529), Section 4.2): the time to solve a grid of 16,807 configurations when finished configurations are dropped from the batch (dynamic shrinking, for a range of shrink factors s) against keeping all of them until the slowest one finishes (the flag approach).

## How to run

Run on a GPU machine. With Python:

```bash
cd experiments/sec4_2_dynamic_shrinking
export PYTHONPATH=../..
python bench_sweep.py --axis 7 --n 1000 --p 10000     # Table 4 (about 1 hour)
python make_table.py
python bench_sweep.py --quick && python make_table.py --quick   # small version, a few minutes
```

With Slurm, using the template `run.sbatch` (arguments: values per hyperparameter, n, p, and optionally a comma list of arms such as `flag,0.99,1`):

```bash
mkdir -p .slurm_logs
sbatch -p <partition> experiments/sec4_2_dynamic_shrinking/run.sbatch 7 1000 10000
sbatch -p <partition> -t 00:20:00 experiments/sec4_2_dynamic_shrinking/run.sbatch quick
```

Here s is the fraction of configurations still running when a resize happens; the package option `shrinking_shrink_fraction` is 1 - s.

## Outputs

All files go to `results/` in this folder (`--quick` runs add `_quick` to the names):

- `sweep_axis<A>_p<P>.json`: for every arm, the times, number of resizes, and supports that differ from the flag approach.
- `ds_sweep.png`: speedup and share of time spent resizing, against s.

`make_table.py` prints Table 4 to the screen.
