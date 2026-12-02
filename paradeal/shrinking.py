"""The control-dependent parallelization problem (Section 2.5) and Dynamic Shrinking
(Section 3.1, Algorithm 6).

Every iterative loop in ParaDeAl runs many configurations at once, and they finish at
different iterations. A finished configuration is always frozen (``torch.where`` keeps its
row). What differs between the strategies is when the batch is compacted:

* ``"flag"``: never (Flag Approach);
* ``"dynamic_shrinking"``: once the running count has fallen to (1 - f) times the current batch size, with
  f = ``shrinking_shrink_fraction`` (the paper's shrink factor s is 1 - f), as long as more
  than N_min = ``shrinking_min_configs_to_shrink`` configurations still run (Dynamic Shrinking);
* ``"only_unstabilized"``: as soon as any configuration has finished;
* ``"max_iterations"``: never, and convergence tests are ignored, so every loop runs to its cap
  (Max Number of Iterations).
"""
from __future__ import annotations

import torch

from .ops import Block


class ShrinkingSchedule:
    """The shrinking strategy shared by every iterative loop (option ``shrinking``)."""

    def __init__(self, strategy="dynamic", fraction=0.05, n_min=50):
        self.strategy, self.fraction, self.n_min = strategy, fraction, n_min
        self._at = 1.0 - fraction
        self.early_stop = strategy != "max_iter"

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.cdpp, cfg.shrink_fraction, cfg.shrink_min)

    def should_shrink(self, n_run, n_batch):
        if self.strategy == "dynamic":
            return n_run <= self._at * n_batch and n_run > self.n_min
        if self.strategy == "only_unstabilized":
            return 0 < n_run < n_batch
        return False

    def stop(self, running, done):
        """Freeze the rows in ``done`` (no-op under "max_iterations")."""
        return running & ~done if self.early_stop else running


def take(v, keep):
    if v is None:
        return None
    if isinstance(v, Block):
        return v.index(keep)
    return v[keep]


def shrink(running, idx, out, B, state, P):
    """Write the finished rows of B to ``out`` and compact every per-configuration tensor
    (the list ``state`` and the dict ``P``) to the running rows (Algorithm 6, lines 17-19)."""
    done = ~running
    out[idx[done]] = B[done]
    keep = running
    return (idx[keep], B[keep], [take(t, keep) for t in state], {k: take(v, keep) for k, v in P.items()},
            running[keep])
