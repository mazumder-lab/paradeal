"""Batched linear-algebra building blocks.

Rows of every (C, p) tensor are configurations. ``Design`` holds the full design (stored as
X^T, shape (p, n)) and computes full-width products either as X^T(X b) or with a
precomputed Gram matrix (Section 3.2). ``Block`` holds one restricted block per configuration
(X_A of shape (C, n, s), or G_AA of shape (C, s, s) in Gram form), used inside the active set,
value modification and the L1+L2 working set.

The order of the floating-point operations is fixed so that, with its default settings, the
package reproduces the coefficients reported in Section 5 of the paper.
"""
from __future__ import annotations

import torch


def soft(v, t):
    """Soft thresholding sign(v) * max(|v| - t, 0) (Equation (12))."""
    return torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)


def hard_k(V, ks, k_max):
    """Keep the k_c largest-magnitude entries of row c (Algorithm 4, ranged overlay).

    One top-k_max per row, then an overlay ``arange(k_max) < k_c`` selects how many to keep."""
    idx = V.abs().topk(k_max, dim=1).indices
    keep = torch.arange(k_max, device=V.device).unsqueeze(0) < ks.unsqueeze(1)
    out = torch.zeros_like(V)
    out.scatter_(1, idx, torch.where(keep, V.gather(1, idx), torch.zeros_like(idx, dtype=V.dtype)))
    return out


def _prox_ridge(v, e, l1, l2):
    """sign(v) max(|v| - e l1, 0) / (1 + 2 e l2), as in the Section 4.1 timing experiments."""
    return torch.sign(v) * torch.clamp((v.abs() - e * l1) / (1 + 2 * e * l2), min=0)


def worse_than(f_new, f_old):
    return f_new > f_old + 1e-6 * f_old.abs()


class Design:
    """The data of one problem: X^T (p, n), y (n,), X^T y as a (1, p) row, optional Gram."""

    def __init__(self, XT, y, gram=False, XTy1=None, G=None):
        self.XT = XT
        self.y = y
        self.p, self.n = XT.shape
        self.XTy1 = (XT @ y)[None, :] if XTy1 is None else XTy1
        if G is None and gram:
            G = XT @ XT.T
        self.G = G
        self.yy = float(y @ y)

    @property
    def gram(self):
        return self.G is not None

    @property
    def device(self):
        return self.XT.device

    @property
    def dtype(self):
        return self.XT.dtype

    # full-width products ------------------------------------------------------------
    def xtx(self, B):
        """X^T X b for every row b of B."""
        if self.G is None:
            return (self.XT @ (self.XT.T @ B.T)).T
        return (self.G @ B.T).T

    def xb_sq(self, B):
        """||X b||^2 per row."""
        if self.G is None:
            return (self.XT.T @ B.T).pow(2).sum(0)
        return (B * self.xtx(B)).sum(1)

    def grad(self, B, l2):
        """Gradient of F_D(b) = ||y - Xb||^2 + l2 ||b||^2 per row."""
        return 2.0 * (self.xtx(B) - self.XTy1) + 2.0 * l2[:, None] * B

    def step(self, B, etas, l1, l2, ridge="gradient"):
        """soft(B - eta grad, eta l1) at full width (Equations (11) and (12)).

        ridge="proximal": the l2 term is taken proximally instead of through the gradient,
        soft(B - eta grad_LS, eta l1) / (1 + 2 eta l2) with grad_LS = 2 (X^T X b - X^T y), as in
        the Section 4.1 timing experiments."""
        e = etas[:, None]
        if ridge == "proximal":
            v = B - e * (2 * (self.xtx(B) - self.XTy1))
            return _prox_ridge(v, e, l1[:, None], l2[:, None])
        return soft(B - e * self.grad(B, l2), e * l1[:, None])

    def fval(self, B, l1, l2):
        """F(b) - ||y||^2 per row."""
        return -2.0 * (B * self.XTy1).sum(1) + self.xb_sq(B) + l1 * B.abs().sum(1) + l2 * (B * B).sum(1)

    def objective(self, B, l1, l2):
        """F(b) = ||y - Xb||^2 + l1 ||b||_1 + l2 ||b||^2 per row, in the working dtype."""
        if self.G is None:
            R = (self.XT.T @ B.T).T - self.y[None, :]
            return (R * R).sum(1) + l1 * B.abs().sum(1) + l2 * (B * B).sum(1)
        return self.yy + self.fval(B, l1, l2)

    def corr(self, B):
        """Correlations X^T (y - X b) per row."""
        if self.G is None:
            R = self.y[None, :] - (self.XT.T @ B.T).T
            return (self.XT @ R.T).T
        return self.XTy1 - self.xtx(B)

    def cross(self, I, J, maskJ=None):
        """Per-row blocks x_i^T x_j, shape (C, |I|, |J|); columns of J zeroed where ~maskJ."""
        if self.G is None:
            XI = self.XT[I]
            XJ = XI if (J is I and maskJ is None) else self.XT[J]
            if maskJ is not None:
                XJ = XJ * maskJ[:, :, None]
            return torch.bmm(XI, XJ.transpose(1, 2))
        out = self.G[I.unsqueeze(2), J.unsqueeze(1)]
        if maskJ is not None:
            out = out * maskJ[:, None, :]
        return out

    def restrict(self, U):
        """The design on the columns U (Union Method, Section 2.6)."""
        G = None if self.G is None else self.G[U][:, U]
        return Design(self.XT[U].contiguous(), self.y, XTy1=self.XTy1[:, U], G=G)

    def block(self, A, mask=None, contiguous=False):
        """Restricted blocks for the per-row index sets A (C, s)."""
        if self.G is None:
            XA = self.XT[A]                               # fresh (C, s, n) gather
            if mask is not None:                          # mask in place: no second copy
                XA.mul_(mask[:, :, None])
            XA = XA.transpose(1, 2)
            if contiguous:
                XA = XA.contiguous()
            return Block(XA=XA)
        GAA = self.G[A.unsqueeze(2), A.unsqueeze(1)]
        if mask is not None:
            m = mask.to(GAA.dtype)
            GAA = GAA * m[:, :, None] * m[:, None, :]
        return Block(GAA=GAA)


class Block:
    """Per-configuration restricted design: X_A (C, n, s) or G_AA = X_A^T X_A (C, s, s)."""

    def __init__(self, XA=None, GAA=None):
        self.XA, self.GAA = XA, GAA

    def __len__(self):
        return (self.XA if self.XA is not None else self.GAA).shape[0]

    def index(self, keep):
        if self.XA is not None:
            return Block(XA=self.XA[keep])
        return Block(GAA=self.GAA[keep])

    def gram_mv(self, b):
        """X_A^T X_A b per row."""
        if self.XA is not None:
            return torch.bmm(self.XA.transpose(1, 2), torch.bmm(self.XA, b.unsqueeze(2))).squeeze(2)
        return torch.bmm(self.GAA, b.unsqueeze(2)).squeeze(2)

    def xb_sq(self, b):
        if self.XA is not None:
            return torch.bmm(self.XA, b.unsqueeze(2)).squeeze(2).pow(2).sum(1)
        return (b * self.gram_mv(b)).sum(1)

    def xty(self, y):
        """X_A^T y per row (only for the X_A form; Gram callers gather X^T y instead)."""
        C = self.XA.shape[0]
        return torch.bmm(self.XA.transpose(1, 2), y.expand(C, -1).unsqueeze(2)).squeeze(2)

    def step(self, b, XATy, etas, l1, l2, ridge="gradient"):
        e = etas[:, None]
        if ridge == "proximal":
            v = b - e * (2 * (self.gram_mv(b) - XATy))
            return _prox_ridge(v, e, l1[:, None], l2[:, None])
        grad = 2.0 * (self.gram_mv(b) - XATy) + 2.0 * l2[:, None] * b
        return soft(b - e * grad, e * l1[:, None])

    def fval(self, b, XATy, l1, l2):
        return -2.0 * (b * XATy).sum(1) + self.xb_sq(b) + l1 * b.abs().sum(1) + l2 * (b * b).sum(1)

    def sigma2(self, iters=200, margin=1.02, seed=0):
        """sigma_max^2 of every block by power iteration from below, times ``margin``."""
        M = self.XA if self.XA is not None else self.GAA
        dev, C, s = M.device, M.shape[0], M.shape[2]
        g = torch.Generator(device=dev).manual_seed(seed)
        v = torch.randn(C, s, 1, device=dev, generator=g, dtype=M.dtype)
        v /= v.norm(dim=1, keepdim=True)
        for _ in range(iters):
            if self.XA is not None:
                w = torch.bmm(self.XA.transpose(1, 2), torch.bmm(self.XA, v))
            else:
                w = torch.bmm(self.GAA, v)
            v = w / w.norm(dim=1, keepdim=True).clamp_min(1e-30)
        if self.XA is not None:
            lam = torch.bmm(self.XA, v).squeeze(2).pow(2).sum(1)
        else:
            lam = (v * torch.bmm(self.GAA, v)).squeeze(2).sum(1)
        return lam * margin


def sigma2_full(design: Design, iters=300, tol=1e-9, seed=0):
    """sigma_max^2(X) by power iteration on X^T X (Section 2.1, L_0 = 2(sigma_max^2 + l2))."""
    dev = design.device
    g = torch.Generator(device=dev).manual_seed(seed)
    # two-product form iterates on X X^T (n x n), which has the same top eigenvalue
    m = design.p if design.G is not None else design.n
    v = torch.randn(m, device=dev, generator=g, dtype=design.dtype)
    v /= v.norm()
    lam = 0.0
    new = 0.0
    for _ in range(iters):
        if design.G is None:
            w = design.XT.T @ (design.XT @ v)
        else:
            w = design.G @ v
        new = float(w.norm())
        v = w / new
        if abs(new - lam) <= tol * new:
            break
        lam = new
    return new
