# ParaDeAl API

ParaDeAl implements the method of the paper ([arXiv:2611.03529](https://arxiv.org/abs/2611.03529)), Deng and Mazumder, **ParaDeAl: Parallel Descent Algorithms for Sparse Regression**. It solves

    min_b  ||y - X b||_2^2 + lambda1 ||b||_1 + lambda2 ||b||_2^2   subject to  ||b||_0 <= k

for a whole grid, or an explicit list, of configurations `(k, lambda1, lambda2, eta, beta_0)` at once, as batched tensors on a GPU (CPU also works). Here `eta` is the step size of support selection and `beta_0` the starting point. The defaults are the paper's final Section 5 configuration for the L0L1, L0L2, and L1L2 modes; `ParaDeAlConfig.section5(mode)` gives the configuration of each mode, including L0L1L2 (see "Section 5 settings" at the end). Section, algorithm, table, and appendix numbers refer to the arXiv version of the paper.

Words used below: **support selection** is the first stage (it picks the k features), **value modification** the second (it refits the coefficients on those features), and **pair swaps** an optional third (it exchanges features while the objective drops). A **chunk** is one batch of configurations solved together. `F(b)` is the training objective above.

## Quick start

```python
import paradeal

d = paradeal.make_synthetic(n=500, p=5000, k_star=20, snr=5.0, rho=0.5)   # standardized X
res = paradeal.fit(d["X"], d["y"], k=[5, 10, 20], lambda2=[0.001, 0.01, 0.1])
res.objective            # F(b) of each configuration, float64
res.coef                 # SparseCoef: res.coef.row(c) -> (columns, values); res.dense()
res.configs.reshape(res.objective)     # back to the grid shape (C_k, C_l1, C_l2, C_eta, C_init)
```

Options can be changed at the call by plain names, e.g. `paradeal.fit(X, y, k=[5, 10], lambda1=[0.1], gradient="gram", active_set=False, pair_swaps=False)`.

## Modes

| mode | problem | how it is solved |
|---|---|---|
| `"L0L2"` (or `"L0+L2"`) | k and lambda2, lambda1 = 0 | support selection, value modification by conjugate gradient, pair swaps |
| `"L0L1"` (or `"L0+L1"`) | k and lambda1, lambda2 = 0 | support selection, value modification by proximal gradient, pair swaps |
| `"L0L1L2"` (or `"L0+L1+L2"`) | k, lambda1, lambda2 | as above (proximal gradient) |
| `"L1L2"` (or `"L1+L2"`, `"elastic_net"`) | lambda1, lambda2, no k | FISTA (an accelerated proximal gradient method) or plain proximal gradient, on all features |

If `mode=None`, it is inferred: all k = 0 gives L1L2; all lambda1 = 0 gives L0L2; all lambda2 = 0 gives L0L1; otherwise L0L1L2.

## Public functions and classes

```python
paradeal.fit(X, y, configs=None, *, mode=None, config=None, inits=None,
             k=None, lambda1=None, lambda2=None, eta=None, init=None, **options) -> Result
```
* `X`: (n, p) numpy array or torch tensor, standardized (checked; see `data_check_standardization`).
* `y`: (n,) response, centered as in the paper (use `paradeal.center`).
* `configs`: a `ConfigSet` from `paradeal.grid(...)` or `paradeal.tuples(...)`, a dict of value lists (treated as a grid), or a list of dicts (an explicit list). Alternatively pass value lists as `k=`, `lambda1=`, `lambda2=`, `eta=`, `init=`, and their grid is solved.
* `config`: a `ParaDeAlConfig` (default: the Section 5 configuration). `**options`: options by name (see "All options"), applied on top of `config`.
* `inits`: optional (m, p) array of starting points; a configuration with `init = j` starts from row j, and `init = -1` (the default) starts from b = 0.
* Configurations are solved in chunks sorted by k and returned in the order given.

```python
paradeal.objective(X, y, B, lambda1, lambda2, device="cpu", block=256) -> np.ndarray   # float64
```
F(b) for every row of B (a dense array, a single vector, or a `SparseCoef`); `lambda1` and `lambda2` are scalars or one value per row. `block` is the number of rows evaluated at once.

```python
paradeal.grid(k=None, lambda1=None, lambda2=None, eta=None, init=None) -> ConfigSet
paradeal.tuples(list_of_dicts)
paradeal.tuples(k=..., lambda1=..., lambda2=..., eta=..., init=...) -> ConfigSet
```
`grid` is the cross product of the value lists, with k outermost (the paper's tensor of shape C_k x C_l1 x C_l2 x C_eta x C_beta, Section 2.4). A missing hyperparameter gets one value: k = 0, lambda = 0, eta = nan (choose the step size automatically), init = -1 (start from zeros). `tuples` takes an explicit list of configurations; scalars are repeated to the common length.

`ConfigSet` fields (numpy arrays, one entry per configuration): `k`, `lambda1`, `lambda2`, `eta`, `init`, plus `shape` (grids only). Methods: `subset(rows)`, `reshape(values)`, `as_records()`.

`Result` fields:
* `coef` (a `SparseCoef`), `configs`, `mode`, `objective` (float64), `support_size`;
* `eta`: the support-selection step size used by each configuration (nan in L1L2);
* `runtime_s`: wall time from the configurations to the final coefficients, including the estimate of sigma_max^2(X) (the largest squared singular value of X) and the step-size search, after an untimed warm-up on a GPU; `timings` (`setup_s`, `pair_swaps_s`, `total_s`);
* `peak_memory_bytes` (peak GPU memory above the data already on the GPU; None on CPU), `resident_memory_bytes`, `chunk_size`, `sigma_max_sq`;
* `info`: per-chunk solver diagnostics (iterations, rounds, compactions, divergence-guard counts);
* `objective_before_swaps`: F before pair swaps, in the working precision (L0 modes with pair swaps);
* `trajectory`: see `Trajectory` below.

Methods: `dense()` (all coefficients as a (C, p) array), `supports()` (the chosen features of each configuration), `summary()` (one line: number of configurations, runtime, chunk size, median support size, objective range).

`SparseCoef(C, p, rows, cols, vals)`: `row(c)`, `nnz()`, `dense(a, b)`, `torch_dense(a, b, device)`, `select(rows)`, `to_scipy()` (needs scipy), `SparseCoef.from_dense(B)`.

```python
paradeal.refit(X, y, supports, lambda1, lambda2, *, config=None, init_coef=None, k=None, **options) -> Result
```
Value modification only, on supports you give (one per row; sizes may differ): for every row c, min ||y - X b||^2 + lambda1_c |b|_1 + lambda2_c |b|^2 with b = 0 outside `supports[c]`. It runs exactly the value-modification code of `fit` (conjugate gradient when lambda1 = 0, otherwise proximal gradient; the same tolerance, step bound, memory strategy, shrinking, and chunking), without support selection, the divergence guard, or pair swaps.
* `supports`: a list of index arrays, a `SparseCoef`, or a dense (C, p) array (its nonzero pattern).
* `lambda1`, `lambda2`: scalars or length-C arrays.
* `init_coef`: warm start, as a `SparseCoef`, a dense (C, p) array, or a list of value arrays aligned with `supports`; default zeros on the support.
* `k`: per-row k used only for batching (padding width and chunking, as in `fit`); defaults to the support sizes and must be at least every support size.
* Returns a `Result` with `mode="refit"` and `eta` = nan.

Reproducing `fit` exactly: run `fit(..., pair_swaps=False, record_trajectory=True)`, then `refit(X, y, [t.selected_support for t in res.trajectory], res.configs.lambda1, res.configs.lambda2, init_coef=[t.selected_values for t in res.trajectory], k=res.configs.k, <same options>)`. This gives `res.coef` bit for bit. The exception is a configuration that the divergence guard re-solved (`info[i]["diverged_resolved"] > 0`), since it was refit with a halved step.

`Trajectory` (one per configuration in `Result.trajectory` when `support_selection_record_trajectory=True`; otherwise `trajectory` is None):
* `supports`, `values`, `objectives`: the distinct supports visited during support selection, in order. An iterate is stored when its support differs from the previously stored one, with the coefficients and objective F of its first iterate on that support. With the active set, the iterates are the sweeps on the active set and the check on all features of every round, plus the first update on all features.
* `lowest_support`, `lowest_values`, `lowest_objective`: the iterate with the lowest F seen.
* `selected_support`, `selected_values`: the support-selection output passed to value modification (the last or the lowest-objective iterate, per `return_iterate`).
* `last(h)`: the last h distinct supports, most recent first.

Objectives are in the working precision. Recording only reads the solver's tensors, so coefficients, objectives, and step sizes are identical with it on or off (tested). A configuration re-solved by the divergence guard keeps only its last solve. The cost is one extra objective evaluation per iteration, plus a copy of the log to the CPU per chunk.

Data helpers:
```python
paradeal.standardize(X, X_test=None, scale="unit_norm", eps=1e-12)
    # mean 0, L2 norm 1 ("unit_std": standard deviation 1); columns with norm below eps
    # (constant columns) become 0
paradeal.center(y, y_test=None)                           # subtract the training mean
paradeal.check_standardized(X, scale="unit_norm", tol=1e-3)  # raises ValueError if not standardized
paradeal.make_synthetic(n, p, k_star, snr, rho=0.0, seed=0, scale="unit_norm", n_test=0)
    # Appendix E (generating y with a given signal-to-noise ratio): Gaussian design with
    # correlation rho^|i-j| between features i and j, standardized; k_star Gaussian coefficients
    # at random positions; noise rescaled so that ||X b*||^2 / ||noise||^2 = snr exactly.
    # Returns a dict with X, y, beta_star, support (and X_test, y_test if n_test > 0).
paradeal.ar1_design(n, p, rho=0.0, rng=None)              # the unstandardized correlated design
```

`ParaDeAlConfig`:
```python
cfg = paradeal.ParaDeAlConfig()                       # defaults (final Section 5 configuration)
cfg = paradeal.ParaDeAlConfig(gradient="gram", pair_swaps=False)       # options by name
cfg.active_set.size_multiplier = 3                    # grouped attribute access, checked on assignment
cfg2 = cfg.replace(shrinking="flag")                  # a copy with changes
paradeal.ParaDeAlConfig.section5("L0L1L2")            # the Section 5 configuration of one mode
print(cfg.describe())                                 # every option: value, meaning, paper section
cfg.describe(markdown=True, width=100); cfg.as_dict(); cfg.rows(); cfg.set(**options)
```
The options are grouped by the part of the method they control. The groups (classes exported from `paradeal`) are `compute` (Compute), `data_check` (DataCheck), `shrinking` (Shrinking), `step_size` (StepSize), `support_selection` (SupportSelection), `active_set` (ActiveSet), `value_modification` (ValueModification), `divergence_guard` (DivergenceGuard), `kkt_refinement` (KKTRefinement), `pair_swaps` (PairSwaps), and `elastic_net` (ElasticNet).

Option names: every option is named `<group>_<field>` (for example `active_set_min_size`). A group's on/off switch is the group name itself (`active_set=False`, `pair_swaps=False`; `pair_swaps_enabled` also works). Some options also have a short name, shown in parentheses in the table below. A misspelled name raises an error that suggests the closest names, and an invalid value raises an error that lists the allowed values.

`ParaDeAlConfig.section5(mode)`: the defaults with `memory_strategy="resize_to_candidate_set"`, the strategy of the Section 5 runs; L0L1L2 also uses `return_iterate="last"` and `pair_swaps=False`, the settings with which the L0+L1+L2 results of Section 5 were computed.

## All options

Defaults are the final Section 5 configuration (Appendix L, "Experimental Setup in Detail") of the L0L1, L0L2, and L1L2 modes, except `memory_strategy`, which defaults to the faster `"union"`; `ParaDeAlConfig.section5(mode)` gives the exact Section 5 configuration of each mode. Paper references: "Sec." is a section, "Alg." an algorithm, and "App." an appendix of the paper. This table is generated by `paradeal.ParaDeAlConfig().describe(markdown=True)`.

| option | allowed values | default | what it does | paper |
|---|---|---|---|---|
| `compute_device` (or `device`) | 'auto', 'cpu', 'cuda', or 'cuda:N' | `'auto'` | Where to run: 'auto' picks the GPU when one is available. | App. L |
| `compute_precision` (or `precision`) | 'float32', 'float64' | `'float32'` | Floating-point precision of all solver arithmetic; the paper uses float32. | App. L |
| `compute_allow_tf32` | True or False | `False` | Allow TensorFloat-32 (TF32) matrix products on NVIDIA GPUs (faster, less accurate); off in the paper. | App. L |
| `compute_gradient` (or `gradient`) | 'two_products', 'gram' | `'two_products'` | 'two_products' computes X^T(X beta) every step and never forms X^T X (best when p > 2n or p is large); 'gram' precomputes X^T X once and reuses it (best when n is much larger than p). | Sec. 3.2, App. A |
| `compute_memory_budget_gb` (or `memory_budget_gb`) | number > 0 | `30.0` | GPU memory (in GB) that the working tensors of one chunk (one batch of configurations) may use; sets how many configurations are solved at once. | App. L |
| `compute_configs_per_chunk` (or `configs_per_chunk`) | None or integer >= 1 | `None` | Fixed number of configurations per chunk; None derives it from the memory budget. | App. L |
| `compute_warmup` | True or False | `True` | Run one tiny untimed solve first on the GPU so timings exclude CUDA start-up. | App. L |
| `compute_seed` | integer >= 0 | `0` | Seed of the random start vectors of the power iterations (which estimate sigma_max^2(X), the largest squared singular value of X). | not in the paper |
| `data_check_standardization` (or `standardization`) | 'unit_norm', 'unit_std', 'none' | `'unit_norm'` | Column scaling checked before solving: 'unit_norm' (mean 0, L2 norm 1, as in Section 5), 'unit_std' (mean 0, standard deviation 1, as in Section 4), or 'none' to skip the check. | Sec. 1 |
| `data_check_tolerance` | number > 0 | `0.001` | Allowed deviation of column means and norms in that check (all-zero columns are allowed). | not in the paper |
| `shrinking_strategy` (or `shrinking`) | 'dynamic_shrinking', 'flag', 'only_unstabilized', 'max_iterations' | `'dynamic_shrinking'` | How every loop handles configurations that finish at different iterations: 'dynamic_shrinking' compacts the batch each time another shrinking_shrink_fraction of it has finished; 'flag' freezes finished configurations but never compacts; 'only_unstabilized' compacts whenever any configuration finishes; 'max_iterations' ignores convergence and runs every loop to its cap. | Sec. 2.5, 3.1 |
| `shrinking_shrink_fraction` | number in (0, 1) | `0.05` | Share of the current batch that must finish before the batch is compacted. The paper's shrink factor s is 1 minus this (0.05 here is s = 0.95). | Sec. 3.1, App. L |
| `shrinking_min_configs_to_shrink` | integer >= 0 | `50` | No compaction once this many or fewer configurations are still running (N_min in Algorithm 6). | Sec. 3.1, App. L |
| `step_size_rule` (or `step_size`) | 'ladder_search', 'fixed_fraction' | `'ladder_search'` | Support-selection step size for configurations without their own eta: 'ladder_search' finds the largest stable step on a geometric ladder; 'fixed_fraction' uses step_size_fixed_fraction / (sigma_max^2(X) + lambda2). | Sec. 3.3 |
| `step_size_fixed_fraction` | number > 0 | `0.9` | Fraction of the stable bound 2/L, with L = 2 (sigma_max^2(X) + lambda2), used by the 'fixed_fraction' rule. | Sec. 4.3 |
| `step_size_ladder_rungs` | integer >= 1 | `17` | Number of candidate steps eta_0 * ratio^j on the ladder, starting at the safe eta_0 = 1/L. | Sec. 3.3, App. L |
| `step_size_ladder_ratio` | number > 1 | `2.0` | Ratio between consecutive candidate steps. | Sec. 3.3, App. L |
| `step_size_probe_iterations` | integer >= 1 | `25` | Support-selection iterations each candidate step is tried for, from beta = 0. | Sec. 3.3, App. L |
| `step_size_share_search` | 'per_k_and_lambda2', 'per_configuration' | `'per_k_and_lambda2'` | 'per_k_and_lambda2' runs one search per distinct (k, lambda2) and shares it across lambda1 and starting points; 'per_configuration' searches for every configuration separately. | App. H |
| `step_size_power_iterations` | integer >= 1 | `300` | Power iterations used to compute sigma_max^2(X). | Sec. 2.1 |
| `step_size_power_tolerance` | number > 0 | `1e-09` | Relative stopping tolerance of that power iteration. | Sec. 2.1 |
| `step_size_block_power_iterations` | integer >= 1 | `200` | Power iterations for sigma_max^2 of each configuration's support columns (sets the value modification step). | Sec. 2.2.2 |
| `step_size_block_power_margin` | number > 0 | `1.02` | Safety factor on that sigma_max^2 (power iteration approaches it from below). | Sec. 2.2.2 |
| `support_selection_max_iterations` | integer >= 1 | `100` | Cap on hard-soft thresholding updates per sweep (M_SS in Algorithm 1). | Alg. 1, App. L |
| `support_selection_unchanged_updates` (or `unchanged_updates`) | integer >= 1 | `1` | Stop once this many consecutive updates leave the support unchanged (r in Appendix C). | Sec. 2.2.1, App. C |
| `support_selection_detect_two_cycles` | True or False | `True` | Also stop when the support returns to the one from two updates back. | Sec. 4.4, App. F |
| `support_selection_return_iterate` (or `return_iterate`) | 'lowest_objective', 'last' | `'lowest_objective'` | 'lowest_objective' returns the iterate with the smallest objective seen; 'last' returns the iterate at which support selection stops. | Sec. 2.2.1, App. P |
| `support_selection_ridge_step` | 'gradient', 'proximal' | `'gradient'` | How lambda2 enters the hard-soft thresholding update: 'gradient' adds 2 lambda2 beta to the gradient (Section 2.1; what Section 5 used); 'proximal' takes it proximally, soft(beta - eta grad, eta lambda1) / (1 + 2 eta lambda2), where grad is the gradient of the squared error, as in the Section 4.1 timing experiments (experiments/sec4_1_parallelism). Applies to support selection and its step-size search only. | Sec. 2.1, 4.1 |
| `support_selection_record_trajectory` (or `record_trajectory`) | True or False | `False` | Keep, per configuration, the distinct supports visited during support selection (in order), the lowest-objective iterate and the selected iterate, as Result.trajectory; results are identical with it on or off. | App. N |
| `active_set` | True or False | `True` | Run support selection on a small set of candidate features, checked against all features each round. | Sec. 2.7, Alg. 5 |
| `active_set_min_size` | integer >= 1 | `250` | Smallest active set size; the size is max(active_set_min_size, active_set_size_multiplier * largest k in the chunk). | App. L |
| `active_set_size_multiplier` | integer >= 1 | `5` | Active set size as a multiple of the largest k in the chunk. | App. L |
| `active_set_fixed_size` | None or integer >= 1 | `None` | Use this active set size for every configuration instead of the rule above. | App. F |
| `active_set_max_rounds` | integer >= 1 | `100` | Cap on active set rounds (M_AS in Algorithm 5). | Alg. 5 |
| `active_set_block_step_size` | 'shared', 'searched_on_active_set' | `'shared'` | Step size of the sweeps on the active-set columns: 'shared' reuses the step searched on all features (what Section 5 used); 'searched_on_active_set' climbs the step-size ladder again on each configuration's first active-set block, starting from the shared step (Algorithm 5, as run in Section 4.4). | Sec. 2.7, 3.3, 4.4 |
| `active_set_first_round_start` | 'hard_thresholded', 'soft_thresholded' | `'hard_thresholded'` | Start of the first sweep on the active set: 'hard_thresholded' starts from the first update on all features, restricted to the active set, keeping its k largest entries (what Section 5 used); 'soft_thresholded' starts from that update before the k largest are kept, as in Algorithm 5 and the Section 4.4 experiments. | Alg. 5, Sec. 4.4 |
| `active_set_batch_across_k` | True or False | `True` | Solve configurations with different k in one batch with a shared active set size; False runs each k in its own chunks. | App. I |
| `value_modification` | True or False | `True` | Refit the coefficients on the selected support (the second stage). False stops after support selection and returns its iterate, as timed in Section 4.1; pair_swaps and kkt_refinement must then be off. | Sec. 2.2.2, 4.1 |
| `value_modification_solver` (or `value_solver`) | 'auto', 'conjugate_gradient', 'proximal_gradient' | `'auto'` | Refit on the fixed support: 'auto' uses conjugate gradients when lambda1 = 0 and proximal gradient otherwise; 'conjugate_gradient' (lambda1 = 0 only) and 'proximal_gradient' force one solver. | Sec. 2.2.2 |
| `value_modification_memory_strategy` (or `memory_strategy`) | 'resize_to_candidate_set', 'maintain_length_p', 'union' | `'union'` | How differing supports are batched: 'resize_to_candidate_set' gathers each configuration's columns (least computation); 'maintain_length_p' keeps length-p vectors with a mask (least preprocessing); 'union' (the default) restricts everything to the union of the supports and is the fastest. | Sec. 2.6, 4.3 |
| `value_modification_tolerance` | number > 0 | `0.0005` | Stop a configuration when its relative change (conjugate gradients: relative residual) falls below this. | App. L |
| `value_modification_cg_max_iterations` | integer >= 1 | `500` | Cap on conjugate-gradient iterations. | Alg. 2 |
| `value_modification_pg_max_iterations` | integer >= 1 | `2000` | Cap on proximal-gradient iterations. | Sec. 2.2.2 |
| `value_modification_step_fraction` | number > 0 | `0.9` | Proximal-gradient step = this fraction / (sigma_max^2 + lambda2). | Sec. 2.2.2 |
| `value_modification_step_bound` | 'restricted', 'global' | `'restricted'` | 'restricted' takes sigma_max from each configuration's support columns (larger steps); 'global' takes sigma_max of the whole X (the conservative step). | Sec. 2.2.2, 4.3 |
| `divergence_guard` | True or False | `True` | Re-solve any configuration whose objective ends above that of beta = 0 (||y||^2), halving its step sizes each attempt. | used in Sec. 5 runs |
| `divergence_guard_max_retries` | integer >= 0 | `10` | Number of halving attempts. | used in Sec. 5 runs |
| `kkt_refinement` | True or False | `False` | Experimental, off in the paper: where a feature outside the support violates the Karush-Kuhn-Tucker (KKT) optimality conditions, re-run support selection, keeping the result only if the objective drops. | not in the paper |
| `kkt_refinement_max_rounds` | integer >= 1 | `20` | Cap on refinement rounds. | not in the paper |
| `kkt_refinement_margin` | number > 0 | `0.001` | Relative slack of the optimality check |gradient_j| <= lambda1. | not in the paper |
| `pair_swaps` | True or False | `True` | After value modification, exchange up to two features in and out of the support while the objective drops (L0 modes only). | Sec. 3.4, Alg. 7 |
| `pair_swaps_moves` | 'pairs', 'single', 'pairs_only' | `'pairs'` | 'pairs' tries all moves (add one or two, swap one for one, drop one add two, swap two for two); 'single' only adds one or swaps one for one; 'pairs_only' only the two-feature moves. | Sec. 3.4 |
| `pair_swaps_candidate_additions` | integer >= 1 | `16` | Number of outside features considered for adding (M in Section 3.4). | Sec. 3.4 |
| `pair_swaps_candidate_drops` | integer >= 1 | `8` | Number of support features considered for two-feature drops (D in Section 3.4). | Sec. 3.4 |
| `pair_swaps_max_rounds` | integer >= 0 | `200` | Cap on swap rounds (M_PS in Algorithm 7). | Sec. 3.4, App. L |
| `pair_swaps_min_relative_improvement` | number > 0 | `1e-07` | A move is applied only if it lowers the objective by more than this fraction (smaller changes are float32 noise). | Sec. 3.4 |
| `pair_swaps_coordinate_steps` | integer >= 1 | `30` | Coordinate steps for the two-coefficient refit when lambda1 > 0. | Sec. 3.4 |
| `pair_swaps_memory_budget_gb` | number > 0 | `6.0` | Memory (in GB) the swap search may use per chunk of configurations. | used in Sec. 5 runs |
| `elastic_net_solver` | 'fista', 'proximal_gradient' | `'fista'` | L1+L2 solver: 'fista' (accelerated proximal gradient, step 1/L; reported in Section 5) or 'proximal_gradient' (plain, step 0.9 * 2/L). | App. L |
| `elastic_net_max_iterations` | integer >= 1 | `5000` | Iteration cap. | App. L |
| `elastic_net_tolerance` | number > 0 | `0.001` | Stop a configuration when its relative change falls below this. | App. L |
| `elastic_net_adaptive_restart` | True or False | `False` | Reset FISTA momentum when it points against the step; tested, not adopted. | App. L |
| `elastic_net_working_set` | True or False | `False` | Solve on a growing set of features, with an optimality check on all features; tested, not adopted. | App. L |
| `elastic_net_working_set_size` | integer >= 1 | `250` | Initial working-set size and smallest growth per round. | App. L |
| `elastic_net_working_set_growth` | 'five_times_support', 'flat' | `'five_times_support'` | Features added per round: 'five_times_support' (up to 5 times the current support) or 'flat' (elastic_net_working_set_size). | App. L |
| `elastic_net_working_set_max_rounds` | integer >= 1 | `100` | Cap on working-set rounds. | App. L |
| `elastic_net_optimality_margin` | number > 0 | `0.001` | Relative slack of the check |gradient_j| <= lambda1 outside the working set. | App. L |

## Notes for users

* **Standardization.** `fit` checks that every column of X has mean 0 and L2 norm 1 (the scaling assumed in the paper). For columns with standard deviation 1, pass `standardization="unit_std"`. Pair swaps need equal column norms; with `standardization="none"` they check the norms and raise an error otherwise. All-zero (constant) columns are allowed.
* **Conjugate gradients.** With standardized columns the Jacobi preconditioner of Algorithm 2 is a multiple of the identity, so the package runs plain conjugate gradients, which take the same steps.
* **Float32 rounding.** Dynamic Shrinking changes the width of batched products, so in float32 a few configurations can end on a different, equally valid, support than with `shrinking="flag"` (paper, Appendix D). In float64 the strategies agree.
* **`shrinking="max_iterations"`** runs every inner loop (support selection, conjugate gradients, proximal gradient, L1+L2) to its cap; the outer loop of the active set keeps its own stopping test.
* **Step sizes with an active set.** By default one searched step size serves both the updates on all features and the sweeps on the active set, and the first sweep on the active set starts from the first update on all features after keeping its k largest entries. `active_set_block_step_size="searched_on_active_set"` searches a second step on each configuration's first active-set block, and `active_set_first_round_start="soft_thresholded"` starts from that update before thresholding (Algorithm 5). Value modification always takes its own step from each configuration's support columns.
* **The L1+L2 working-set variant** (`elastic_net_working_set=True`) ignores `eta` and `inits`.
* **Support selection only.** `value_modification=False` returns the support-selection iterate itself; pair swaps and the optimality refinement must then be off. `support_selection_ridge_step="proximal"` applies lambda2 proximally, soft(b - eta * 2(X^T X b - X^T y), eta * lambda1) / (1 + 2 eta lambda2), in support selection and its step-size search; value modification and L1+L2 always keep lambda2 in the gradient.
* **Lowest-objective rule and dense starts.** A start with more than k nonzeros (dense `inits`, or the soft-thresholded active-set start) is never returned as the lowest-objective iterate.
* **Memory of value modification.** `resize_to_candidate_set` holds one (C, n, k_max) block of gathered columns per chunk; `maintain_length_p` holds several (C, p) tensors; `union` (the default) works on the union of the supports, is the smallest when the supports overlap, and was the fastest in Section 4.3 and on the Section 5 grids. `memory_budget_gb` bounds the chunk size.
* **Pair swaps** run as one pass over all configurations after the solver chunks, so their batch widths do not depend on the chunking.
* **Mode checks.** L0L1 requires lambda2 = 0 and L0L2 requires lambda1 = 0; use L0L1L2 for both.

## Module map

| module | contents |
|---|---|
| `config.py` | `ParaDeAlConfig` and its option groups, validation, `describe()`, `section5()` |
| `solver.py` | `fit`, `refit`, `objective`: chunking, step sizes, the two stages, divergence guard, pair swaps, timing |
| `grid.py` | `grid`, `tuples`, `ConfigSet` |
| `data.py` | `standardize`, `center`, `check_standardized`, `make_synthetic`, `ar1_design` |
| `ops.py` | batched products (`Design`: X^T(Xb) or the Gram matrix X^T X; `Block`: per-configuration column blocks), soft and hard thresholding, power iteration |
| `shrinking.py` | the shrinking strategies and the Dynamic Shrinking compaction |
| `stepsize.py` | ladder search for the largest stable step size, fixed-fraction step |
| `support.py` | support-selection sweeps (stopping rule, two-update cycle check, lowest-objective rule) |
| `active_set.py` | active set procedure and its size rule |
| `value_mod.py` | value modification: conjugate gradient or proximal gradient, three memory strategies |
| `enet.py` | L1+L2: proximal gradient or FISTA (with the restart option), working-set variant |
| `pair_swap.py` | pair swaps |
| `kkt.py` | experimental optimality (Karush-Kuhn-Tucker) refinement (off by default) |
| `result.py` | `Result`, `SparseCoef` |
| `trajectory.py` | `Trajectory` and the read-only support-selection recorder |

## Section 5 settings

`paradeal.ParaDeAlConfig.section5(mode)` gives the settings used in Section 5 of the paper; they differ from the defaults only in `memory_strategy` (`"resize_to_candidate_set"` instead of `"union"`). The scripts in `experiments/sec5_real_data/` use them.
