# ParaDeAl: Parallel Descent Algorithms for Sparse Regression

ParaDeAl fits sparse linear regression models for a **whole grid of hyperparameters at once on a GPU**. Instead of solving one configuration after another, it stacks every configuration into one tensor and moves them all forward together.

> Adam Deng and Rahul Mazumder. **ParaDeAl: Parallel Descent Algorithms for Sparse Regression.** arXiv:2611.03529, 2026. [Paper](https://arxiv.org/abs/2611.03529) · [PDF](https://arxiv.org/pdf/2611.03529)

It solves

```
minimize   ||y - X b||²  +  λ1 ||b||₁  +  λ2 ||b||²      subject to   ||b||₀ ≤ k
```

for every configuration `(k, λ1, λ2, step size η, starting point β₀)` you give it. The constraint `||b||₀ ≤ k` means "use at most k features", so you choose the support size directly instead of tuning a penalty until it lands near the size you want.

---

## Why use ParaDeAl

- **You set the number of features directly.** Ask for k = 5, 10, or 20 features, and you will get exactly that, with L1 and/or L2 shrinkage on top.
- **A whole grid in one run.** Thousands of configurations are solved together. On the six real datasets of Section 5 and Appendix M of the paper, with ParaDeAl on one NVIDIA L40S GPU and each competitor on one CPU core, solving the configurations chosen by the competitor, ParaDeAl is:
  - **5.9–268× faster than L0Learn** on the 10×10 and 30×30 grids, and 1.5–10× faster on the 100×100 grids, which include supports of up to 500 features (with one tie, on NHANES in the L0+L1 mode);
  - **3.2–52× faster than glmnet** for the elastic net, at the same training objective (within 0.3% on the three datasets of Table 9);
  - **23–320× faster than skglm** and **546–5,060× faster than scikit-learn**, which solve one configuration at a time.
- **As accurate as L0Learn on sparse models.** With pair swaps (the default), L0Learn's objective divided by ParaDeAl's is between 0.98 and 1.01 for k ≤ 50 on every dataset, with one exception (0.957, Air Quality in the L0+L2 mode with k ≤ 5). For k ≤ 100, L0Learn's test error divided by ParaDeAl's is between 0.89 and 1.07 (Section 5.5).
- **Large problems.** Section 4.4 runs support selection with n = 1,000 and up to p = 10⁶ features on one GPU; the active set keeps most of the work on a small set of candidate features.
- **Every design choice is a switch.** All the variants studied in the paper can be turned on or off by name (see [Options](#options)), so you can compare them on your own data.

### When it is a good fit

- Choosing a sparse model by cross-validation or a validation set, where you need solutions for many `(k, λ)` values.
- Feature selection for interpretation, where you want exactly k features.
- Running the same model over many starting points or step sizes to check stability.
- Wide data (p much larger than n), from thousands to about a million features.

### When it is not

- You need one solution only, on a CPU-only machine: a CPU path solver such as L0Learn or glmnet is simpler.
- Your data does not fit in GPU memory. ParaDeAl keeps X on the GPU in float32, so n × p × 4 bytes must fit, plus working memory for the configurations (for example, X alone takes 40 GB for n = 10⁴ and p = 10⁶). It also runs on a CPU, where solving the configurations together is still faster than solving them one at a time, but much slower than on a GPU (12.1× and 35× respectively on the benchmark of Section 4.1).
- You need certified optimal solutions: ParaDeAl finds good approximate solutions (like L0Learn), not proofs of optimality.

---

## Install

```bash
git clone https://github.com/mazumder-lab/paradeal.git && cd paradeal
pip install -e .              # needs Python ≥ 3.9, PyTorch ≥ 2.0 (with CUDA for GPU use), NumPy
pip install -e ".[test]"      # optional: pytest, scipy, and scikit-learn for the tests
```

## Quick start

```python
import numpy as np
import paradeal

# Synthetic data: 500 rows, 5,000 correlated features, 20 of them truly in the model.
d = paradeal.make_synthetic(n=500, p=5000, k_star=20, snr=5.0, rho=0.5)
X, y = d["X"], d["y"]          # X has columns with mean 0 and L2 norm 1

# Best subset with a ridge penalty (L0+L2): a 4 x 5 grid of (k, lambda2), solved together.
res = paradeal.fit(X, y, k=[5, 10, 20, 40], lambda2=np.geomspace(1e-3, 1, 5))

print(res.summary())           # mode, number of configurations, runtime, median support size, objective range
res.objective                  # objective of each configuration
res.supports()                 # chosen features of each configuration
res.dense()                    # coefficients, one row per configuration
```

Using your own data: standardize first, since ParaDeAl checks this before solving.

```python
X_train, X_test = paradeal.standardize(X_train, X_test)   # mean 0, L2 norm 1, using training statistics
y_train, y_test = paradeal.center(y_train, y_test)
```

More examples, including the elastic net and lists of specific configurations, are in [`examples/quickstart.py`](examples/quickstart.py).

### The four modes

| mode | problem | how it is solved |
|---|---|---|
| `"L0L2"` | at most k features, ridge penalty | support selection, then conjugate gradient on the chosen features, then pair swaps |
| `"L0L1"` | at most k features, lasso penalty | support selection, then proximal gradient on the chosen features, then pair swaps |
| `"L0L1L2"` | at most k features, both penalties | as above |
| `"L1L2"` | elastic net, no limit on k | FISTA on all features |

The mode is inferred from which hyperparameters you pass, or can be set with `mode=...`.

### Grids or lists of configurations

```python
paradeal.fit(X, y, k=[5, 10], lambda1=[0.1, 0.01])                 # grid: all 4 combinations
paradeal.fit(X, y, paradeal.tuples([{"k": 5, "lambda1": 0.1},       # list: exactly these 2
                                    {"k": 10, "lambda1": 0.01}]))
```

---

## How it works

ParaDeAl has two stages, plus an optional third (Section 2 of the paper):

1. **Support selection** picks which k features to use: gradient steps followed by keeping the k largest coefficients (iterative hard thresholding), stopping when the chosen features stop changing.
2. **Value modification** fits the coefficients on those features only: conjugate gradient when λ1 = 0, proximal gradient otherwise.
3. **Pair swaps** then try exchanging up to two features in and out of the support, and refit after every accepted exchange (Section 3.4). This matters most when features are correlated.

Every configuration goes through these stages at the same time, as one batch of tensors. Two problems come from doing this in parallel, and ParaDeAl handles both:

- **Configurations finish at different times.** **Dynamic shrinking** (Section 3.1) removes finished configurations from the batch every so often, instead of computing all of them until the slowest one finishes.
- **Configurations use different features.** The **memory strategy** (Sections 2.6 and 4.3) decides how value modification stores supports that differ from one configuration to the next.

---

## Options

Every option has a plain name, a default (the settings used in Section 5 of the paper, except the faster memory strategy `"union"`; `ParaDeAlConfig.section5(mode)` gives the Section 5 settings exactly), and an error message that suggests the right name or lists the allowed values if you mistype one. Change options in any of three ways:

```python
# 1. Directly in fit()
paradeal.fit(X, y, k=[5, 10], gradient="gram", active_set=False, pair_swaps=False)

# 2. Through a config object, grouped by stage
cfg = paradeal.ParaDeAlConfig()
cfg.active_set.size_multiplier = 3
cfg.value_modification.memory_strategy = "maintain_length_p"
paradeal.fit(X, y, k=[5, 10], config=cfg)

# 3. See every option, its value, what it does, and its paper section
print(paradeal.ParaDeAlConfig().describe())
```

### The options you may wish to change

| what you want | option | choices (default first) | paper |
|---|---|---|---|
| How the gradient is computed | `gradient` | `"two_products"`: compute X^T(Xβ), never form X^TX (best when p is large) · `"gram"`: precompute X^TX once (best when n is much larger than p) | Sec. 3.2, App. A |
| How to handle configurations that finish at different times | `shrinking` | `"dynamic_shrinking"` (drop finished ones every so often) · `"flag"` (run all until the slowest finishes) · `"only_unstabilized"` (drop each one as soon as it finishes) · `"max_iterations"` (fixed number of steps) | Sec. 3.1, 4.2 |
| How often to drop finished configurations | `shrinking_shrink_fraction` | `0.05` (compact once another 5% have finished) | Sec. 3.1 |
| Value modification solver | `value_solver` | `"auto"` (conjugate gradient if λ1 = 0, else proximal gradient) · `"conjugate_gradient"` · `"proximal_gradient"` | Sec. 2.2.2 |
| Memory strategy for value modification | `memory_strategy` | `"union"` (use the union of all chosen features; fastest) · `"resize_to_candidate_set"` (copy each configuration's chosen columns; used in Section 5) · `"maintain_length_p"` (keep all p features, masked) | Sec. 2.6, 4.3 |
| Use the active set | `active_set` | `True` · `False` | Sec. 2.7, 4.4 |
| Active set size | `active_set_size_multiplier`, `active_set_min_size`, `active_set_fixed_size` | `5` (size = max(250, 5k)) · `250` · `None` | Sec. 4.4, App. F |
| Pair swaps after value modification | `pair_swaps` | `True` · `False` | Sec. 3.4 |
| Which support selection returns | `return_iterate` | `"lowest_objective"` · `"last"` | Sec. 2.2.1, App. P |
| Stopping rule for support selection | `support_selection_unchanged_updates` | `1` (stop once the support stops changing) | App. C |
| Step size | `step_size` | `"ladder_search"` (largest stable step, Sec. 3.3) · `"fixed_fraction"` (0.9 of the safe bound) | Sec. 3.3 |
| Elastic net solver | `elastic_net_solver` | `"fista"` (accelerated proximal gradient) · `"proximal_gradient"` | Sec. 5, App. L |
| Hardware and precision | `device`, `precision` | `"auto"`, `"cpu"`, `"cuda"` · `"float32"`, `"float64"` | App. L |
| GPU memory for one batch of configurations, in GB | `memory_budget_gb` | `30` | App. L |

The full table of all options is in [`docs/API.md`](docs/API.md#all-options).

---

## Reproducing the paper

The scripts in [`experiments/`](experiments) compute the experimental tables and figures of the main text of the [paper](https://arxiv.org/abs/2611.03529); each folder has a README with the commands, a `--quick` version, and a Slurm template.

| paper | what it shows | folder |
|---|---|---|
| Section 4.1, Tables 2 and 3 | parallel versus one at a time, on GPU and CPU; different GPUs | [`sec4_1_parallelism`](experiments/sec4_1_parallelism) |
| Section 4.2, Table 4 | dynamic shrinking versus running every configuration to the end | [`sec4_2_dynamic_shrinking`](experiments/sec4_2_dynamic_shrinking) |
| Section 4.3, Table 5 | resize to candidate set, maintain length p, and union | [`sec4_3_memory_tradeoff`](experiments/sec4_3_memory_tradeoff) |
| Section 4.4, Table 6 and Figure 4 | time and objective with and without the active set | [`sec4_4_active_set`](experiments/sec4_4_active_set) |
| Section 5, Tables 8 and 9 | ParaDeAl versus L0Learn, glmnet, scikit-learn, and skglm on real data | [`sec5_real_data`](experiments/sec5_real_data) |

`paradeal.ParaDeAlConfig.section5(mode)` gives the settings used in Section 5.

## Tests

```bash
pip install -e ".[test]"
pytest tests/          # small CPU problems; well under a minute
```

## License

ParaDeAl is released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{deng2026paradeal,
  title   = {{ParaDeAl}: Parallel Descent Algorithms for Sparse Regression},
  author  = {Deng, Adam and Mazumder, Rahul},
  journal = {arXiv preprint arXiv:2611.03529},
  year    = {2026}
}
```
