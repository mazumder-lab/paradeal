"""Every solver option, grouped by the part of the method it controls.

Paper references are to Deng and Mazumder, "ParaDeAl: Parallel Descent Algorithms for Sparse
Statistics" (arXiv:2611.03529, https://arxiv.org/abs/2611.03529).

``ParaDeAlConfig`` holds one sub-config per component of ParaDeAl:

=====================  ===========================================================  =========
group                  what it controls                                              paper
=====================  ===========================================================  =========
``compute``            device, precision, gradient form, memory budget                Sec. 3.2, App. L
``data_check``         the standardization checked before solving                    Sec. 1
``shrinking``          how loops treat configurations that finish early              Sec. 2.5, 3.1
``step_size``          step size (learning rate) selection                           Sec. 3.3
``support_selection``  the first stage: sweeps, stopping rule, returned iterate      Sec. 2.2.1
``active_set``         the active set procedure                                      Sec. 2.7
``value_modification`` the second stage: refit on the selected support               Sec. 2.2.2, 2.6
``divergence_guard``   re-solving configurations that diverged                       used in Sec. 5 runs
``kkt_refinement``     experimental optimality re-check (off in the paper)           not in the paper
``pair_swaps``         the local search after value modification                     Sec. 3.4
``elastic_net``        the L1+L2 mode (no limit on the number of features)           App. L
=====================  ===========================================================  =========

The defaults are the final configuration of the Section 5 experiments (Appendix L,
"Experimental Setup in Detail") for the L0L1, L0L2, and L1L2 modes, except that
``memory_strategy`` defaults to the faster ``"union"`` (Section 4.3).
``ParaDeAlConfig.section5(mode)`` gives the exact configuration used for each mode in those
experiments: ``memory_strategy="resize_to_candidate_set"``, and for L0L1L2 also
``return_iterate="last"`` and ``pair_swaps=False``.

Options can be set in three ways::

    cfg = ParaDeAlConfig()
    cfg.active_set.size_multiplier = 5                       # attribute access
    cfg = ParaDeAlConfig(gradient="gram", pair_swaps=False)  # flat keywords
    paradeal.fit(X, y, k=[5, 10], lambda2=[0.1], gradient="gram", active_set=False)

Flat keyword names are ``<group>_<field>`` (e.g. ``active_set_size_multiplier``,
``pair_swaps_max_rounds``), ``<group>`` for a group's ``enabled`` switch (e.g.
``pair_swaps=False``), and the short aliases listed in ``ALIASES`` (e.g. ``gradient``,
``memory_strategy``, ``value_solver``). ``ParaDeAlConfig.describe()`` prints every option.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from types import SimpleNamespace
from typing import Optional

MODES = ("L0L1", "L0L2", "L0L1L2", "L1L2")
L0_MODES = ("L0L1", "L0L2", "L0L1L2")


def opt(default, help, section, choices=None, check=None, allowed=None):
    """A documented option: ``choices`` (tuple of allowed values) or ``check`` (predicate,
    described by ``allowed``)."""
    return field(default=default, metadata={"help": help, "section": section, "choices": choices,
                                            "check": check, "allowed": allowed})


_pos_int = (lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1, "integer >= 1")
_nonneg_int = (lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0, "integer >= 0")
_pos_float = (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0, "number > 0")
_unit = (lambda v: isinstance(v, (int, float)) and 0 < v < 1, "number in (0, 1)")
_bool = (lambda v: isinstance(v, bool), "True or False")
_opt_pos_int = (lambda v: v is None or _pos_int[0](v), "None or integer >= 1")
_opt_pos_float = (lambda v: v is None or _pos_float[0](v), "None or number > 0")


class _Group:
    """Validation and readable printing shared by the sub-configs."""

    def __setattr__(self, name, value):
        names = {f.name for f in fields(self)}
        if name not in names:
            raise AttributeError(f"{type(self).__name__} has no option {name!r}; options: {sorted(names)}")
        f = next(f for f in fields(self) if f.name == name)
        _validate(type(self).__name__, f, value)
        object.__setattr__(self, name, value)

    def __post_init__(self):
        for f in fields(self):
            _validate(type(self).__name__, f, getattr(self, f.name))


def _validate(owner, f, value):
    m = f.metadata
    group = next((g for g, cls in GROUPS.items() if cls.__name__ == owner), None) if "GROUPS" in globals() else None
    name = owner + "." + f.name if group is None else (group if f.name == "enabled" else f"{group}_{f.name}")
    if m.get("choices") is not None and value not in m["choices"]:
        raise ValueError(f"option {name} = {value!r} is not allowed; choose one of "
                         + ", ".join(repr(c) for c in m["choices"]))
    if m.get("check") is not None and not m["check"](value):
        raise ValueError(f"option {name} = {value!r} is not allowed; expected {m['allowed']}")


def _c(*vals):
    return vals


# ---------------------------------------------------------------------------- groups

@dataclass
class Compute(_Group):
    device: str = opt("auto", "Where to run: 'auto' picks the GPU when one is available.", "App. L",
                      check=lambda v: isinstance(v, str) and (v in ("auto", "cpu", "cuda") or v.startswith("cuda:")),
                      allowed="'auto', 'cpu', 'cuda', or 'cuda:N'")
    precision: str = opt("float32", "Floating-point precision of all solver arithmetic; the paper uses float32.",
                         "App. L", choices=("float32", "float64"))
    allow_tf32: bool = opt(False, "Allow TensorFloat-32 (TF32) matrix products on NVIDIA GPUs (faster, less accurate); off in the paper.",
                           "App. L", check=_bool[0], allowed=_bool[1])
    gradient: str = opt("two_products",
                        "'two_products' computes X^T(X beta) every step and never forms X^T X (best when p > 2n or p is large); "
                        "'gram' precomputes X^T X once and reuses it (best when n is much larger than p).",
                        "Sec. 3.2, App. A", choices=("two_products", "gram"))
    memory_budget_gb: float = opt(30.0, "GPU memory (in GB) that the working tensors of one chunk (one batch of configurations) may use; "
                                  "sets how many configurations are solved at once.",
                                  "App. L", check=_pos_float[0], allowed=_pos_float[1])
    configs_per_chunk: Optional[int] = opt(None, "Fixed number of configurations per chunk; None derives it from the memory budget.",
                                           "App. L", check=_opt_pos_int[0], allowed=_opt_pos_int[1])
    warmup: bool = opt(True, "Run one tiny untimed solve first on the GPU so timings exclude CUDA start-up.",
                       "App. L", check=_bool[0], allowed=_bool[1])
    seed: int = opt(0, "Seed of the random start vectors of the power iterations (which estimate sigma_max^2(X), the "
                    "largest squared singular value of X).", "not in the paper",
                    check=_nonneg_int[0], allowed=_nonneg_int[1])


@dataclass
class DataCheck(_Group):
    standardization: str = opt("unit_norm",
                               "Column scaling checked before solving: 'unit_norm' (mean 0, L2 norm 1, as in Section 5), "
                               "'unit_std' (mean 0, standard deviation 1, as in Section 4), or 'none' to skip the check.",
                               "Sec. 1", choices=("unit_norm", "unit_std", "none"))
    tolerance: float = opt(1e-3, "Allowed deviation of column means and norms in that check (all-zero columns are allowed).",
                           "not in the paper", check=_pos_float[0], allowed=_pos_float[1])


@dataclass
class Shrinking(_Group):
    strategy: str = opt("dynamic_shrinking",
                        "How every loop handles configurations that finish at different iterations: "
                        "'dynamic_shrinking' compacts the batch each time another shrinking_shrink_fraction of it has finished; "
                        "'flag' freezes finished configurations but never compacts; "
                        "'only_unstabilized' compacts whenever any configuration finishes; "
                        "'max_iterations' ignores convergence and runs every loop to its cap.",
                        "Sec. 2.5, 3.1", choices=("dynamic_shrinking", "flag", "only_unstabilized", "max_iterations"))
    shrink_fraction: float = opt(0.05, "Share of the current batch that must finish before the batch is compacted. The paper's "
                                 "shrink factor s is 1 minus this (0.05 here is s = 0.95).",
                                 "Sec. 3.1, App. L", check=_unit[0], allowed=_unit[1])
    min_configs_to_shrink: int = opt(50, "No compaction once this many or fewer configurations are still running (N_min in Algorithm 6).",
                                     "Sec. 3.1, App. L", check=_nonneg_int[0], allowed=_nonneg_int[1])


@dataclass
class StepSize(_Group):
    rule: str = opt("ladder_search",
                    "Support-selection step size for configurations without their own eta: 'ladder_search' finds the "
                    "largest stable step on a geometric ladder; 'fixed_fraction' uses step_size_fixed_fraction / (sigma_max^2(X) + lambda2).",
                    "Sec. 3.3", choices=("ladder_search", "fixed_fraction"))
    fixed_fraction: float = opt(0.9, "Fraction of the stable bound 2/L, with L = 2 (sigma_max^2(X) + lambda2), used by the 'fixed_fraction' rule.",
                                "Sec. 4.3", check=_pos_float[0], allowed=_pos_float[1])
    ladder_rungs: int = opt(17, "Number of candidate steps eta_0 * ratio^j on the ladder, starting at the safe eta_0 = 1/L.",
                            "Sec. 3.3, App. L", check=_pos_int[0], allowed=_pos_int[1])
    ladder_ratio: float = opt(2.0, "Ratio between consecutive candidate steps.", "Sec. 3.3, App. L",
                              check=lambda v: isinstance(v, (int, float)) and v > 1, allowed="number > 1")
    probe_iterations: int = opt(25, "Support-selection iterations each candidate step is tried for, from beta = 0.",
                                "Sec. 3.3, App. L", check=_pos_int[0], allowed=_pos_int[1])
    share_search: str = opt("per_k_and_lambda2",
                            "'per_k_and_lambda2' runs one search per distinct (k, lambda2) and shares it across lambda1 and "
                            "starting points; 'per_configuration' searches for every configuration separately.",
                            "App. H", choices=("per_k_and_lambda2", "per_configuration"))
    power_iterations: int = opt(300, "Power iterations used to compute sigma_max^2(X).", "Sec. 2.1",
                                check=_pos_int[0], allowed=_pos_int[1])
    power_tolerance: float = opt(1e-9, "Relative stopping tolerance of that power iteration.", "Sec. 2.1",
                                 check=_pos_float[0], allowed=_pos_float[1])
    block_power_iterations: int = opt(200, "Power iterations for sigma_max^2 of each configuration's support columns (sets the value modification step).",
                                      "Sec. 2.2.2", check=_pos_int[0], allowed=_pos_int[1])
    block_power_margin: float = opt(1.02, "Safety factor on that sigma_max^2 (power iteration approaches it from below).",
                                    "Sec. 2.2.2", check=_pos_float[0], allowed=_pos_float[1])


@dataclass
class SupportSelection(_Group):
    max_iterations: int = opt(100, "Cap on hard-soft thresholding updates per sweep (M_SS in Algorithm 1).", "Alg. 1, App. L",
                              check=_pos_int[0], allowed=_pos_int[1])
    unchanged_updates: int = opt(1, "Stop once this many consecutive updates leave the support unchanged (r in Appendix C).",
                                 "Sec. 2.2.1, App. C", check=_pos_int[0], allowed=_pos_int[1])
    detect_two_cycles: bool = opt(True, "Also stop when the support returns to the one from two updates back.",
                                  "Sec. 4.4, App. F", check=_bool[0], allowed=_bool[1])
    return_iterate: str = opt("lowest_objective",
                              "'lowest_objective' returns the iterate with the smallest objective seen; 'last' returns "
                              "the iterate at which support selection stops.",
                              "Sec. 2.2.1, App. P", choices=("lowest_objective", "last"))
    ridge_step: str = opt("gradient",
                          "How lambda2 enters the hard-soft thresholding update: 'gradient' adds 2 lambda2 beta to the "
                          "gradient (Section 2.1; what Section 5 used); 'proximal' takes it proximally, "
                          "soft(beta - eta grad, eta lambda1) / (1 + 2 eta lambda2), where grad is the gradient of the squared "
                          "error, as in the Section 4.1 timing experiments (experiments/sec4_1_parallelism). "
                          "Applies to support selection and its step-size search only.",
                          "Sec. 2.1, 4.1", choices=("gradient", "proximal"))
    record_trajectory: bool = opt(False, "Keep, per configuration, the distinct supports visited during support selection "
                                         "(in order), the lowest-objective iterate and the selected iterate, as "
                                         "Result.trajectory; results are identical with it on or off.",
                                  "App. N", check=_bool[0], allowed=_bool[1])


@dataclass
class ActiveSet(_Group):
    enabled: bool = opt(True, "Run support selection on a small set of candidate features, checked against all features each round.",
                        "Sec. 2.7, Alg. 5", check=_bool[0], allowed=_bool[1])
    min_size: int = opt(250, "Smallest active set size; the size is max(active_set_min_size, active_set_size_multiplier * "
                        "largest k in the chunk).", "App. L", check=_pos_int[0], allowed=_pos_int[1])
    size_multiplier: int = opt(5, "Active set size as a multiple of the largest k in the chunk.", "App. L",
                               check=_pos_int[0], allowed=_pos_int[1])
    fixed_size: Optional[int] = opt(None, "Use this active set size for every configuration instead of the rule above.",
                                    "App. F", check=_opt_pos_int[0], allowed=_opt_pos_int[1])
    max_rounds: int = opt(100, "Cap on active set rounds (M_AS in Algorithm 5).", "Alg. 5", check=_pos_int[0], allowed=_pos_int[1])
    block_step_size: str = opt("shared",
                               "Step size of the sweeps on the active-set columns: 'shared' reuses the step searched on all features (what "
                               "Section 5 used); 'searched_on_active_set' climbs the step-size ladder again on each "
                               "configuration's first active-set block, starting from the shared step (Algorithm 5, as "
                               "run in Section 4.4).",
                               "Sec. 2.7, 3.3, 4.4", choices=("shared", "searched_on_active_set"))
    first_round_start: str = opt("hard_thresholded",
                                 "Start of the first sweep on the active set: 'hard_thresholded' starts from the first update on all "
                                 "features, restricted to the active set, keeping its k largest entries (what Section 5 "
                                 "used); 'soft_thresholded' starts from that update before the k largest are kept, as in "
                                 "Algorithm 5 and the Section 4.4 experiments.",
                                 "Alg. 5, Sec. 4.4", choices=("hard_thresholded", "soft_thresholded"))
    batch_across_k: bool = opt(True, "Solve configurations with different k in one batch with a shared active set size; "
                                     "False runs each k in its own chunks.",
                               "App. I", check=_bool[0], allowed=_bool[1])


@dataclass
class ValueModification(_Group):
    enabled: bool = opt(True, "Refit the coefficients on the selected support (the second stage). False stops after "
                              "support selection and returns its iterate, as timed in Section 4.1; pair_swaps and "
                              "kkt_refinement must then be off.", "Sec. 2.2.2, 4.1", check=_bool[0], allowed=_bool[1])
    solver: str = opt("auto",
                      "Refit on the fixed support: 'auto' uses conjugate gradients when lambda1 = 0 and proximal gradient "
                      "otherwise; 'conjugate_gradient' (lambda1 = 0 only) and 'proximal_gradient' force one solver.",
                      "Sec. 2.2.2", choices=("auto", "conjugate_gradient", "proximal_gradient"))
    memory_strategy: str = opt("union",
                               "How differing supports are batched: 'resize_to_candidate_set' gathers each configuration's "
                               "columns (least computation); 'maintain_length_p' keeps length-p vectors with a mask (least "
                               "preprocessing); 'union' (the default) restricts everything to the union of the supports and is the "
                               "fastest.",
                               "Sec. 2.6, 4.3", choices=("resize_to_candidate_set", "maintain_length_p", "union"))
    tolerance: float = opt(5e-4, "Stop a configuration when its relative change (conjugate gradients: relative residual) "
                                 "falls below this.", "App. L", check=_pos_float[0], allowed=_pos_float[1])
    cg_max_iterations: int = opt(500, "Cap on conjugate-gradient iterations.", "Alg. 2",
                                 check=_pos_int[0], allowed=_pos_int[1])
    pg_max_iterations: int = opt(2000, "Cap on proximal-gradient iterations.", "Sec. 2.2.2",
                                 check=_pos_int[0], allowed=_pos_int[1])
    step_fraction: float = opt(0.9, "Proximal-gradient step = this fraction / (sigma_max^2 + lambda2).", "Sec. 2.2.2",
                               check=_pos_float[0], allowed=_pos_float[1])
    step_bound: str = opt("restricted",
                          "'restricted' takes sigma_max from each configuration's support columns (larger steps); "
                          "'global' takes sigma_max of the whole X (the conservative step).",
                          "Sec. 2.2.2, 4.3", choices=("restricted", "global"))


@dataclass
class DivergenceGuard(_Group):
    enabled: bool = opt(True, "Re-solve any configuration whose objective ends above that of beta = 0 (||y||^2), halving its "
                        "step sizes each attempt.", "used in Sec. 5 runs", check=_bool[0], allowed=_bool[1])
    max_retries: int = opt(10, "Number of halving attempts.", "used in Sec. 5 runs", check=_nonneg_int[0], allowed=_nonneg_int[1])


@dataclass
class KKTRefinement(_Group):
    enabled: bool = opt(False, "Experimental, off in the paper: where a feature outside the support violates the "
                               "Karush-Kuhn-Tucker (KKT) optimality conditions, re-run support selection, keeping the "
                               "result only if the objective drops.", "not in the paper", check=_bool[0], allowed=_bool[1])
    max_rounds: int = opt(20, "Cap on refinement rounds.", "not in the paper", check=_pos_int[0], allowed=_pos_int[1])
    margin: float = opt(1e-3, "Relative slack of the optimality check |gradient_j| <= lambda1.", "not in the paper",
                        check=_pos_float[0], allowed=_pos_float[1])


@dataclass
class PairSwaps(_Group):
    enabled: bool = opt(True, "After value modification, exchange up to two features in and out of the support while "
                              "the objective drops (L0 modes only).", "Sec. 3.4, Alg. 7", check=_bool[0], allowed=_bool[1])
    moves: str = opt("pairs", "'pairs' tries all moves (add one or two, swap one for one, drop one add two, swap two for "
                              "two); 'single' only adds one or swaps one for one; 'pairs_only' only the two-feature moves.",
                     "Sec. 3.4", choices=("pairs", "single", "pairs_only"))
    candidate_additions: int = opt(16, "Number of outside features considered for adding (M in Section 3.4).", "Sec. 3.4",
                                   check=_pos_int[0], allowed=_pos_int[1])
    candidate_drops: int = opt(8, "Number of support features considered for two-feature drops (D in Section 3.4).", "Sec. 3.4",
                               check=_pos_int[0], allowed=_pos_int[1])
    max_rounds: int = opt(200, "Cap on swap rounds (M_PS in Algorithm 7).", "Sec. 3.4, App. L", check=_nonneg_int[0],
                          allowed=_nonneg_int[1])
    min_relative_improvement: float = opt(1e-7, "A move is applied only if it lowers the objective by more than this "
                                                "fraction (smaller changes are float32 noise).", "Sec. 3.4",
                                          check=_pos_float[0], allowed=_pos_float[1])
    coordinate_steps: int = opt(30, "Coordinate steps for the two-coefficient refit when lambda1 > 0.", "Sec. 3.4",
                                check=_pos_int[0], allowed=_pos_int[1])
    memory_budget_gb: float = opt(6.0, "Memory (in GB) the swap search may use per chunk of configurations.", "used in Sec. 5 runs",
                                  check=_pos_float[0], allowed=_pos_float[1])


@dataclass
class ElasticNet(_Group):
    solver: str = opt("fista", "L1+L2 solver: 'fista' (accelerated proximal gradient, step 1/L; reported in Section 5) or "
                               "'proximal_gradient' (plain, step 0.9 * 2/L).", "App. L",
                      choices=("fista", "proximal_gradient"))
    max_iterations: int = opt(5000, "Iteration cap.", "App. L", check=_pos_int[0], allowed=_pos_int[1])
    tolerance: float = opt(1e-3, "Stop a configuration when its relative change falls below this.", "App. L",
                           check=_pos_float[0], allowed=_pos_float[1])
    adaptive_restart: bool = opt(False, "Reset FISTA momentum when it points against the step; tested, not adopted.",
                                 "App. L", check=_bool[0], allowed=_bool[1])
    working_set: bool = opt(False, "Solve on a growing set of features, with an optimality check on all features; tested, "
                                   "not adopted.", "App. L", check=_bool[0], allowed=_bool[1])
    working_set_size: int = opt(250, "Initial working-set size and smallest growth per round.", "App. L",
                                check=_pos_int[0], allowed=_pos_int[1])
    working_set_growth: str = opt("five_times_support", "Features added per round: 'five_times_support' (up to 5 times "
                                                        "the current support) or 'flat' (elastic_net_working_set_size).",
                                  "App. L", choices=("five_times_support", "flat"))
    working_set_max_rounds: int = opt(100, "Cap on working-set rounds.", "App. L", check=_pos_int[0],
                                      allowed=_pos_int[1])
    optimality_margin: float = opt(1e-3, "Relative slack of the check |gradient_j| <= lambda1 outside the working set.",
                                   "App. L", check=_pos_float[0], allowed=_pos_float[1])


GROUPS = {
    "compute": Compute, "data_check": DataCheck, "shrinking": Shrinking, "step_size": StepSize,
    "support_selection": SupportSelection, "active_set": ActiveSet, "value_modification": ValueModification,
    "divergence_guard": DivergenceGuard, "kkt_refinement": KKTRefinement, "pair_swaps": PairSwaps,
    "elastic_net": ElasticNet,
}

# one-line titles of the groups, printed by ParaDeAlConfig.describe()
GROUP_TITLES = {
    "compute": "where and how the arithmetic runs",
    "data_check": "the standardization check before solving",
    "shrinking": "configurations that finish at different times",
    "step_size": "step size (learning rate) of support selection",
    "support_selection": "the first stage, which picks the k features",
    "active_set": "running support selection on a small set of candidate features",
    "value_modification": "the second stage, which refits the coefficients on the chosen features",
    "divergence_guard": "re-solving configurations that diverged",
    "kkt_refinement": "experimental optimality re-check (off in the paper)",
    "pair_swaps": "exchanging features after value modification",
    "elastic_net": "the L1+L2 mode (no limit on the number of features)",
}

# short keyword names accepted by ParaDeAlConfig(...) and fit(...)
ALIASES = {
    "device": ("compute", "device"),
    "precision": ("compute", "precision"),
    "gradient": ("compute", "gradient"),
    "memory_budget_gb": ("compute", "memory_budget_gb"),
    "configs_per_chunk": ("compute", "configs_per_chunk"),
    "standardization": ("data_check", "standardization"),
    "shrinking": ("shrinking", "strategy"),
    "step_size": ("step_size", "rule"),
    "return_iterate": ("support_selection", "return_iterate"),
    "unchanged_updates": ("support_selection", "unchanged_updates"),
    "record_trajectory": ("support_selection", "record_trajectory"),
    "memory_strategy": ("value_modification", "memory_strategy"),
    "value_solver": ("value_modification", "solver"),
    "elastic_net_solver": ("elastic_net", "solver"),
}


def _flat_names():
    names = dict(ALIASES)
    for g, cls in GROUPS.items():
        for f in fields(cls):
            names[f"{g}_{f.name}"] = (g, f.name)
            if f.name == "enabled":
                names[g] = (g, "enabled")
    return names


FLAT_NAMES = _flat_names()


@dataclass
class ParaDeAlConfig:
    """All options of ParaDeAl, grouped by component. The defaults are the final Section 5
    configuration (Appendix L) of the L0L1, L0L2, and L1L2 modes, except the faster
    ``memory_strategy="union"``; ``section5`` gives the exact Section 5 configuration."""
    compute: Compute = field(default_factory=Compute)
    data_check: DataCheck = field(default_factory=DataCheck)
    shrinking: Shrinking = field(default_factory=Shrinking)
    step_size: StepSize = field(default_factory=StepSize)
    support_selection: SupportSelection = field(default_factory=SupportSelection)
    active_set: ActiveSet = field(default_factory=ActiveSet)
    value_modification: ValueModification = field(default_factory=ValueModification)
    divergence_guard: DivergenceGuard = field(default_factory=DivergenceGuard)
    kkt_refinement: KKTRefinement = field(default_factory=KKTRefinement)
    pair_swaps: PairSwaps = field(default_factory=PairSwaps)
    elastic_net: ElasticNet = field(default_factory=ElasticNet)

    def __init__(self, **options):
        for g, cls in GROUPS.items():
            v = options.pop(g, None)
            if isinstance(v, cls):
                object.__setattr__(self, g, copy.deepcopy(v))
            elif isinstance(v, dict):
                object.__setattr__(self, g, cls(**v))
            else:
                object.__setattr__(self, g, cls())
                if v is not None:          # a flat alias such as shrinking="flag" or pair_swaps=False
                    options[g] = v
        self.set(**options)

    def set(self, **options) -> "ParaDeAlConfig":
        """Set options by flat name (see FLAT_NAMES); returns self."""
        for name, value in options.items():
            if name not in FLAT_NAMES:
                import difflib
                close = difflib.get_close_matches(name, list(FLAT_NAMES), n=5, cutoff=0.5)
                raise TypeError(f"unknown ParaDeAl option {name!r}" + (f"; did you mean one of {close}?" if close
                                else "; see ParaDeAlConfig.describe() for the list"))
            g, f = FLAT_NAMES[name]
            setattr(getattr(self, g), f, value)
        return self

    def replace(self, **options) -> "ParaDeAlConfig":
        """A copy with some options changed (flat names)."""
        return copy.deepcopy(self).set(**options)

    def __repr__(self):
        changed = [(n, v) for n, _, v, d, _, _ in self.rows() if v != d]
        inner = ", ".join(f"{n}={v!r}" for n, v in changed)
        return f"ParaDeAlConfig({inner})" if inner else "ParaDeAlConfig(<defaults>)"

    def rows(self):
        """(flat name, allowed values, value, default, meaning, paper section) for every option."""
        out = []
        for g, cls in GROUPS.items():
            grp = getattr(self, g)
            for f in fields(cls):
                m = f.metadata
                name = g if f.name == "enabled" else f"{g}_{f.name}"
                allowed = ", ".join(repr(c) for c in m["choices"]) if m["choices"] else m["allowed"]
                out.append((name, allowed, getattr(grp, f.name), f.default, m["help"], m["section"]))
        return out

    def describe(self, markdown=False, width=100) -> str:
        """Every option with its current value, meaning, allowed values, and paper section.

        Plain text wrapped to ``width`` columns by default; ``markdown=True`` gives the table of
        docs/API.md."""
        rows = self.rows()
        if markdown:
            lines = ["| option | allowed values | default | what it does | paper |", "|---|---|---|---|---|"]
            short = {v: k for k, v in ALIASES.items()}
            for g, cls in GROUPS.items():
                for f in fields(cls):
                    if (g, f.name) in short:
                        short[g if f.name == "enabled" else f"{g}_{f.name}"] = short.pop((g, f.name))
            for n, a, _, d, h, s in rows:
                alias = f" (or `{short[n]}`)" if n in short and short[n] != n else ""
                lines.append(f"| `{n}`{alias} | {a} | `{d!r}` | {h} | {s} |")
            return "\n".join(lines)
        return self._describe_text(width)

    def _describe_text(self, width=100) -> str:
        """Plain-text listing, one block per option, wrapped to ``width`` columns."""
        import textwrap
        short = {v: k for k, v in ALIASES.items()}
        wrap = textwrap.TextWrapper(width=width, initial_indent=" " * 6, subsequent_indent=" " * 6,
                                    break_on_hyphens=False, break_long_words=False)
        lines = ["ParaDeAl options. Defaults are the paper's final Section 5 configuration, except the faster",
                 "memory_strategy=\"union\"; ParaDeAlConfig.section5(mode) gives the exact Section 5 configuration.",
                 "Set any option by the name shown, e.g. paradeal.fit(X, y, k=[5], pair_swaps=False).", ""]
        for g, cls in GROUPS.items():
            grp = getattr(self, g)
            lines.append(f"{g}: {GROUP_TITLES[g]}")
            for f in fields(cls):
                m = f.metadata
                name = g if f.name == "enabled" else f"{g}_{f.name}"
                v = getattr(grp, f.name)
                head = f"  {name} = {v!r}"
                if v != f.default:
                    head += f"   (changed; default {f.default!r})"
                alias = short.get((g, f.name))
                if alias and alias != name:
                    head += f"   (short name: {alias})"
                lines.append(head)
                allowed = ", ".join(repr(c) for c in m["choices"]) if m["choices"] else m["allowed"]
                where = {"not in the paper": "Not described in the paper.",
                         "used in Sec. 5 runs": "Used in the Section 5 runs; not described in the paper."
                         }.get(m["section"], f"Paper: {m['section']}.")
                lines.extend(wrap.wrap(f"{m['help']} Allowed: {allowed}. {where}"))
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def as_dict(self) -> dict:
        return {n: v for n, _, v, _, _, _ in self.rows()}

    @classmethod
    def section5(cls, mode: str, **options) -> "ParaDeAlConfig":
        """The configuration of the Section 5 runs for one mode.

        All modes: the defaults with ``memory_strategy="resize_to_candidate_set"``, the strategy
        used for the Section 5 runs (the default ``"union"`` is faster and
        gives solutions of the same quality on average, but not identical ones). L0L1L2 additionally uses ``return_iterate="last"`` and
        ``pair_swaps=False``, the settings with which the L0+L1+L2 results of Section 5 were computed."""
        mode = normalize_mode(mode)
        options = {"memory_strategy": "resize_to_candidate_set", **options}
        if mode == "L0L1L2":
            options = {"return_iterate": "last", "pair_swaps": False, **options}
        return cls(**options)

    # internal flat view used by the solver modules ---------------------------------------
    def internal(self) -> SimpleNamespace:
        c, s, st, ss = self.compute, self.shrinking, self.step_size, self.support_selection
        a, v, pg, e = self.active_set, self.value_modification, self.pair_swaps, self.elastic_net
        return SimpleNamespace(
            device=c.device, dtype=c.precision, allow_tf32=c.allow_tf32, gram=c.gradient == "gram",
            mem_budget_bytes=int(c.memory_budget_gb * 2**30), chunk_size=c.configs_per_chunk,
            warmup=c.warmup, seed=c.seed,
            standardization=None if self.data_check.standardization == "none" else self.data_check.standardization,
            standardization_tol=self.data_check.tolerance,
            cdpp={"dynamic_shrinking": "dynamic", "flag": "flag", "only_unstabilized": "only_unstabilized",
                  "max_iterations": "max_iter"}[s.strategy],
            shrink_fraction=s.shrink_fraction, shrink_min=s.min_configs_to_shrink,
            eta_rule={"ladder_search": "ladder", "fixed_fraction": "fraction"}[st.rule],
            eta_fraction=st.fixed_fraction, ladder_size=st.ladder_rungs, ladder_ratio=st.ladder_ratio,
            probe_iters=st.probe_iterations,
            eta_share={"per_k_and_lambda2": "k_l2", "per_configuration": "config"}[st.share_search],
            sigma_power_iters=st.power_iterations, sigma_power_tol=st.power_tolerance,
            block_power_iters=st.block_power_iterations, block_power_margin=st.block_power_margin,
            ss_max_iter=ss.max_iterations, stop_r=ss.unchanged_updates, two_cycle=ss.detect_two_cycles,
            support_return={"lowest_objective": "best", "last": "last"}[ss.return_iterate],
            record_trajectory=ss.record_trajectory, ss_ridge=ss.ridge_step,
            value_mod=v.enabled,
            active_set=a.enabled, as_min_size=a.min_size, as_mult=a.size_multiplier, as_size=a.fixed_size,
            as_max_rounds=a.max_rounds, as_batch_across_k=a.batch_across_k,
            as_block_eta=a.block_step_size == "searched_on_active_set",
            as_soft_start=a.first_round_start == "soft_thresholded",
            vm_solver={"auto": "auto", "conjugate_gradient": "cg", "proximal_gradient": "pg"}[v.solver],
            cmtp={"resize_to_candidate_set": "resize", "maintain_length_p": "maintain_p", "union": "union"}[v.memory_strategy],
            vm_tol=v.tolerance, cg_max_iter=v.cg_max_iterations, vm_max_iter=v.pg_max_iterations,
            vm_eta_fraction=v.step_fraction, vm_step=v.step_bound,
            divergence_guard=self.divergence_guard.enabled, max_retry=self.divergence_guard.max_retries,
            kkt_refine=self.kkt_refinement.enabled, kkt_rounds=self.kkt_refinement.max_rounds,
            kkt_margin=self.kkt_refinement.margin,
            pair_swaps=pg.enabled, ps_moves={"pairs": "pair", "single": "single", "pairs_only": "paironly"}[pg.moves],
            ps_add=pg.candidate_additions, ps_drop=pg.candidate_drops, ps_max_rounds=pg.max_rounds,
            ps_rel_eps=pg.min_relative_improvement, ps_cd_steps=pg.coordinate_steps,
            ps_chunk_bytes=int(pg.memory_budget_gb * 2**30),
            enet_accel=e.solver == "fista", enet_max_iter=e.max_iterations, enet_tol=e.tolerance,
            enet_restart=e.adaptive_restart, enet_active_set=e.working_set, enet_as_size=e.working_set_size,
            enet_as_growth={"five_times_support": "5x", "flat": "flat"}[e.working_set_growth],
            enet_as_max_rounds=e.working_set_max_rounds, enet_kkt_margin=e.optimality_margin,
        )


_MODE_ALIASES = {"L0L1": "L0L1", "L0+L1": "L0L1", "L0L2": "L0L2", "L0+L2": "L0L2", "L0L1L2": "L0L1L2",
                 "L0+L1+L2": "L0L1L2", "L1L2": "L1L2", "L1+L2": "L1L2", "elastic_net": "L1L2"}


def normalize_mode(mode):
    m = _MODE_ALIASES.get(mode)
    if m is None:
        raise ValueError(f"mode {mode!r} is not allowed; choose one of 'L0L1', 'L0L2', 'L0L1L2', 'L1L2' "
                         "(or 'L0+L1', 'L0+L2', 'L0+L1+L2', 'L1+L2')")
    return m
