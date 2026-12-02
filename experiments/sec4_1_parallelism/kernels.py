"""Kernels of the Section 4.1 experiment (Table 2 and the first column of Table 3).

The kernels follow the implementation used for the paper, expression for expression:

* the *parallel* (ParaDeAl) arm: support selection for every configuration at once, as one
  (C_k x C_l1 x C_l2 x C_eta x C_beta x p x m) tensor, with the gradient assembled by the
  Overarching Method (Section 2.3) and computed as X^T (X beta), hard thresholding by the sort
  overlay of Algorithm 4, and the Maintaining Length p memory strategy (every iterate keeps
  length p);
* the *iterative* arm: the same mathematics for one configuration at a time in a Python loop
  (k slowest, then lambda1, lambda2, eta, beta_0 fastest). The package provides no such mode.

Both arms run a fixed number of iterations with no early termination (the Max Number of
Iterations approach to the Control-Dependent Parallelization Problem), so every arm performs
the same arithmetic. Only support selection (the first stage) is timed; value modification is
not part of this experiment.

The proximal step is soft(b - eta grad, eta l1) / (1 + 2 eta l2) with grad = 2 (X^T X b - X^T y).
By default ``paradeal.fit`` adds the l2 term to the gradient instead; with
``support_selection_ridge_step="proximal"`` it uses the same step, which four_way.py runs as
additional, separately labeled arms (``--arms package_gpu,package_cpu``).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

# --------------------------------------------------------------------- problem definitions

PAPER = dict(n=500, p=1000, m=1, k_true=25, snr_std_ratio=5.0, seed=0,
             ks=[5, 10, 25, 50, 100],
             etas=[5e-4, 2e-4, 1e-4, 5e-5, 2e-5],
             c_beta=5, init_scale=0.1, iters=1000)

# lambda grids. "zeros" is the grid of the run whose timings are printed in Table 2 (and in
# the first column of Table 3). "positive" is the grid stated in the text of Section 4.1.
GRIDS = {"zeros": [0.0, 0.01, 0.1, 1.0, 10.0],
         "positive": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}

QUICK = dict(n=100, p=200, m=1, k_true=5, snr_std_ratio=5.0, seed=0,
             ks=[2, 5], etas=[2e-3, 1e-3], c_beta=2, init_scale=0.1, iters=50,
             lambdas=[0.01, 1.0])


def sync(device):
    """Flush the CUDA queue so perf_counter measures execution, not launch."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def bench(fn, device, reps=3, warmup=1):
    """Wall-clock seconds per repetition, warm-up excluded, CUDA synchronized."""
    for _ in range(warmup):
        fn()
    sync(device)
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(device)
        out.append(time.perf_counter() - t0)
    return out


# --------------------------------------------------------------------- data

def standardize(X, eps=1e-12, unbiased=False):
    """Column-wise mean 0 and (population) standard deviation 1; constant columns -> 0."""
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, keepdim=True, unbiased=unbiased)
    return (X - mu) / sd.clamp_min(eps)


def check_standardized(X, tol=1e-4):
    mu, sd = X.mean(dim=0), X.std(dim=0, unbiased=False)
    return bool(mu.abs().max() < tol and (sd - 1).abs().max() < tol)


def make_data_published(n, p, m, k_true=25, snr_std_ratio=5.0, seed=0):
    """The instance of the published run (torch generator, seed 0).

    The noise is scaled so that std(signal) / std(noise) = snr_std_ratio = 5, i.e. a
    squared-norm signal-to-noise ratio ||X beta*||^2 / ||eps||^2 of about 25 (the value
    stated in the paper; four_way.py records the realized ratio)."""
    g = torch.Generator().manual_seed(seed)
    X = standardize(torch.randn(n, p, generator=g))
    beta_true = torch.zeros(p, m)
    idx = torch.randperm(p, generator=g)[:k_true]
    beta_true[idx] = torch.randn(k_true, m, generator=g)
    signal = X @ beta_true
    noise = torch.randn(n, m, generator=g)
    noise = noise * (signal.std() / (snr_std_ratio * noise.std()))
    return X, signal + noise, beta_true, idx


def make_data_package(n, p, k_true=25, snr=25.0, seed=0):
    """Algorithm 8 (Synthetic Data Generation, Appendix E) via the package:
    standard deviation 1 columns, SNR met exactly. A different random instance than the
    published run, so per-configuration objectives differ from the paper's."""
    import paradeal
    d = paradeal.make_synthetic(n=n, p=p, k_star=k_true, snr=snr, rho=0.0, seed=seed, scale="unit_std")
    X = torch.tensor(d["X"], dtype=torch.float32)
    Y = torch.tensor(d["y"], dtype=torch.float32).reshape(-1, 1)
    return X, Y, torch.tensor(d["beta_star"], dtype=torch.float32).reshape(-1, 1), torch.tensor(d["support"])


def make_inits_published(c_beta, p, m, scale=0.1, seed=1):
    """The C_beta random starting points of the published run, shared by every (k, l1, l2, eta)."""
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(c_beta, p, m, generator=g)


def make_inits_stated(p, m, seed=1):
    """The five starting points listed in the text of Section 4.1: zeros, ones, minus ones,
    standard Gaussian, uniform on [-1, 1]. (The published run used make_inits_published.)"""
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.zeros(p, m), torch.ones(p, m), -torch.ones(p, m),
                        torch.randn(p, m, generator=g), 2 * torch.rand(p, m, generator=g) - 1])


# --------------------------------------------------------------------- parallel kernels (ParaDeAl arm)

def mp_parallel(betas, Ks):
    """H_k for every configuration at once (sort + ranged overlay, Algorithm 4)."""
    p, m = betas.shape[-2:]
    bs = betas.reshape(-1, p, m)
    B = bs.shape[0]
    flat_bs = bs.view(B, -1)
    _, indices = torch.sort(flat_bs.abs(), dim=1, descending=True)
    large_enough = torch.arange(p * m, device=betas.device).unsqueeze(0) < Ks.unsqueeze(1)
    overlay = torch.zeros_like(indices, dtype=torch.bool).scatter_(1, indices, large_enough)
    return (flat_bs * overlay).view(betas.shape)


def ks_to_Ks(ks, repeat, device):
    """One k per flattened configuration, k varying slowest."""
    return ks.view(-1, 1).expand(-1, repeat).reshape(-1).to(device)


def is_close(beta_new, beta_old, tol):
    return torch.sum((beta_new - beta_old) ** 2) ** 0.5 < tol


def grad_overarching(Y, X, XTX, XTY, betas, product="Xbeta"):
    """Batched gradient, Overarching style: fold the configuration axis into the columns and
    issue one product, X^T (X cols) ("Xbeta") or (X^T X) cols ("XTX")."""
    p, m = betas.shape[-2:]
    B = betas.numel() // (p * m)
    cols = betas.reshape(B, p, m).permute(1, 0, 2).reshape(p, B * m)
    prod = (XTX @ cols) if product == "XTX" else (X.T @ (X @ cols))
    out = 2 * (prod - XTY.repeat(1, B))
    return out.reshape(p, B, m).permute(1, 0, 2).reshape(betas.shape)


def PGD_l2nc_fullfrac(betas, etas, l1s, l2s):
    """Soft threshold with the l2 shrinkage kept inside the fraction (published form)."""
    Etas = etas[None, None, None, :, None, None, None]
    L1s = l1s[None, :, None, None, None, None, None]
    L2s = l2s[None, None, :, None, None, None, None]
    return torch.sign(betas) * torch.clamp((betas.abs() - Etas * L1s) / (1 + 2 * Etas * L2s), min=0)


def GD_7d(Y, X, XTX, XTY, betas, etas, l1s, l2s, product="Xbeta"):
    ngd = betas - etas.view(1, 1, 1, -1, 1, 1, 1) * grad_overarching(Y, X, XTX, XTY, betas, product)
    return PGD_l2nc_fullfrac(ngd, etas, l1s, l2s)


def IHT_7d(Y, X, XTX, XTY, betas, l1s, l2s, etas, Ks, tol, iters, early_stop=False, product="Xbeta"):
    """Support selection for the whole grid. early_stop=False (used for the table) runs exactly
    ``iters`` iterations; early_stop=True is the Flag Approach. Returns (betas, iterations)."""
    Ck, Cl1, Cl2, Ceta, Cbeta, p, m = betas.shape
    newbetas = betas.clone()
    if early_stop:
        keep_going = torch.ones(Ck * Cl1 * Cl2 * Ceta * Cbeta, device=betas.device)
    for i in range(iters):
        oldbetas = newbetas
        newbetas = GD_7d(Y, X, XTX, XTY, newbetas, etas, l1s, l2s, product)
        newbetas = mp_parallel(newbetas, Ks)
        if early_stop:
            keep_going -= keep_going * torch.vmap(is_close, in_dims=(0, 0, None))(
                newbetas.reshape(-1, p, m), oldbetas.reshape(-1, p, m), tol)
            if torch.sum(keep_going) < 0.5:
                return newbetas, i + 1
    return newbetas, iters


def full_betas(inits, Ck, Cl1, Cl2, Ceta, device):
    """Broadcast the C_beta initializations across every (k, l1, l2, eta)."""
    Cbeta, p, m = inits.shape
    return inits.to(device).view(1, 1, 1, 1, Cbeta, p, m).expand(Ck, Cl1, Cl2, Ceta, Cbeta, p, m).contiguous()


# --------------------------------------------------------------------- iterative kernels (baseline arm)

def mp_single(W, k):
    """H_k for one configuration: keep the k largest-magnitude entries."""
    flat = W.reshape(-1)
    idx = torch.topk(flat.abs(), k, largest=True).indices
    overlay = torch.zeros_like(flat)
    overlay[idx] = 1.0
    return (flat * overlay).view(W.shape)


def pgd_onebeta(beta, eta, l1, l2):
    return torch.sign(beta) * torch.clamp((beta.abs() - eta * l1) / (1 + 2 * eta * l2), min=0)


def single_grad(Y, X, XTX, XTY, beta, product="Xbeta"):
    if product == "XTX":
        return 2 * (XTX @ beta - XTY)
    return 2 * (X.T @ (X @ beta) - XTY)


def sIHT(Y, X, XTX, XTY, beta, l1, l2, eta, k, tol, iters, early_stop=False, product="Xbeta"):
    newbeta = beta.clone()
    for i in range(iters):
        oldbeta = newbeta
        newbeta = pgd_onebeta(newbeta - eta * single_grad(Y, X, XTX, XTY, newbeta, product), eta, l1, l2)
        newbeta = mp_single(newbeta, k)
        if early_stop and is_close(newbeta, oldbeta, tol):
            return newbeta, i + 1
    return newbeta, iters


def solve_all_iterative(Y, X, XTX, XTY, inits, ks, l1s, l2s, etas, tol, iters,
                        early_stop=False, collect=True, product="Xbeta"):
    """The no-ParaDeAl baseline: one single-configuration solve at a time, in the order of the
    flattened 7-D tensor (k slowest, then lambda1, lambda2, eta, beta_0 fastest)."""
    out, used = [], []
    for k in ks:
        for l1 in l1s:
            for l2 in l2s:
                for eta in etas:
                    for b0 in inits:
                        b, it = sIHT(Y, X, XTX, XTY, b0, l1, l2, eta, int(k), tol, iters, early_stop, product)
                        used.append(it)
                        if collect:
                            out.append(b)
    return (torch.stack(out) if collect else None), used


# --------------------------------------------------------------------- scoring

def config_table(ks, l1s, l2s, etas, c_beta):
    """(C, 5) rows (k, l1, l2, eta, init index), k slowest and beta_0 fastest."""
    rows = [(k, a, b, e, j) for k in ks for a in l1s for b in l2s for e in etas for j in range(c_beta)]
    return rows


def objectives64(X, Y, B, l1, l2):
    """F(b) = ||y - Xb||^2 + l1 ||b||_1 + l2 ||b||^2 in float64 on the CPU, per row of B (C, p)."""
    X64, Y64 = X.double().cpu(), Y.double().cpu().reshape(-1)
    b = B.double().cpu()
    rss = ((Y64[None, :] - b @ X64.T) ** 2).sum(dim=1)
    l1 = torch.as_tensor(l1, dtype=torch.float64)
    l2 = torch.as_tensor(l2, dtype=torch.float64)
    return (rss + l1 * b.abs().sum(1) + l2 * (b ** 2).sum(1)).numpy()


def support_hashes(B):
    """A short hash of each row's support (sorted nonzero indices), for exact support comparison."""
    nz = (B != 0).cpu().numpy()
    return [hashlib.sha1(np.flatnonzero(r).astype(np.int32).tobytes()).hexdigest()[:16] for r in nz]
