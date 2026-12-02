# Section 4.3: Computation-memory tradeoffs

This script computes Table 5 of the paper ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529), Section 4.3): the time and peak GPU memory of three ways to store the different supports of many configurations during value modification (Resizing to Candidate Set, Maintaining Length p, and the Union Method), for two setups with 50,000 and 625 configurations.

## How to run

Run from the repository root on a GPU machine. With Python:

```bash
python experiments/sec4_3_memory_tradeoff/cmtp_benchmark.py --setup A
python experiments/sec4_3_memory_tradeoff/cmtp_benchmark.py --setup B
python experiments/sec4_3_memory_tradeoff/make_table.py
```

Add `--quick` to all three commands for a small version that runs in about a minute. `--help` lists the other options.

With Slurm, using the template `run.sbatch` (both setups, then the table, about 15 minutes):

```bash
mkdir -p .slurm_logs
sbatch -p <partition> experiments/sec4_3_memory_tradeoff/run.sbatch
sbatch -p <partition> -t 00:20:00 experiments/sec4_3_memory_tradeoff/run.sbatch --quick
```

## Outputs

All files go to `results/` in this folder (`--quick` runs add `_quick` to the names):

- `cmtp_<setup>.json` and `cmtp_<setup>_objectives.npz`: times, peak memory, and per-configuration objectives of the three methods.
- `table_cmtp.csv` and `table_cmtp.tex`: Table 5, also printed to the screen.
