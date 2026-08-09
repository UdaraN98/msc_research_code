"""
Learned-weight MinTrace projection head (Experiment F1).

Motivation from the mamba ablation (see README): free-form learned G
(mamba_recon_erm, WRMSSE 1.119) underperforms the closed-form MinTrace-OLS
projection (mamba_recon_projection_ols, 0.901); inverse-variance WLS with
*assumed* weights actively hurts (mamba_recon_levelwise_wls, 1.164). The
conclusion driving this module: the projection *structure* should stay
fixed (coherence guaranteed), and only the per-level *weighting* should be
learned — closer to ERM's flexibility but regularized down to O(n_levels)
or O(n_all) parameters instead of a free (n_bottom x n_all) matrix.

    y~ = S (Sᵀ W S)^-1 Sᵀ W ŷ,      W = diag(softplus(w) + eps)

- Coherent for ANY w: y~ = S @ x for x = (SᵀWS)^-1 SᵀWŷ, so y~ always lies
  in col(S) — the guarantee comes from the structure, not the weights.
- softplus(w) = 1 at init (w = softplus^-1(1)) makes W = I, which recovers
  ProjectionOLSLoss's fixed projection P = S(SᵀS)^-1Sᵀ exactly. That is the
  "identity-at-init" property here: an untrained head reproduces the
  current best closed-form method, not a no-op.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _softplus_inverse(y: float) -> float:
    return math.log(math.expm1(y))


class LearnedMinTProjection(nn.Module):
    """
    Coherence-guaranteed projection with a learned diagonal weighting.

    tying='level' ties w to hierarchy levels (n_levels params — the
    regularized default, matching the ERM lesson that free-form weighting
    overfits). tying='node' gives one weight per series (n_all params, F1b).

    solver='cholesky' materializes and factorizes the (n_bottom x n_bottom)
    matrix SᵀWS directly — exact, O(m^3), default on CUDA.
    solver='cg' runs `cg_iters` unrolled conjugate-gradient iterations using
    implicit matvecs v -> Sᵀ(W(Sv)) — never materializes SᵀWS, differentiable
    by construction (plain autograd over the Python loop) — default on
    MPS/CPU.
    """

    def __init__(
        self,
        S_t: torch.Tensor,
        tying: str = 'level',
        level_idx_arrays: list | None = None,
        solver: str = 'cg',
        cg_iters: int = 15,
        eps: float = 1e-4,
    ):
        super().__init__()
        if tying not in ('level', 'node'):
            raise ValueError(f"tying must be 'level' or 'node', got {tying!r}")
        n_all, n_bottom = S_t.shape
        self.register_buffer('S_t', S_t)
        self.tying    = tying
        self.solver   = solver
        self.cg_iters = cg_iters
        self.eps      = eps

        w0 = _softplus_inverse(1.0)
        if tying == 'level':
            if not level_idx_arrays:
                raise ValueError("tying='level' requires non-empty level_idx_arrays")
            membership = torch.zeros(n_all, dtype=torch.long)
            for level, idxs in enumerate(level_idx_arrays):
                membership[idxs] = level
            self.register_buffer('level_membership', membership)
            self.w = nn.Parameter(torch.full((len(level_idx_arrays),), w0))
        else:
            self.w = nn.Parameter(torch.full((n_all,), w0))

    def _w_diag(self) -> torch.Tensor:
        if self.tying == 'level':
            w_level = F.softplus(self.w) + self.eps
            return w_level[self.level_membership]
        return F.softplus(self.w) + self.eps

    def _cg_solve(self, STW: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """K unrolled CG iterations solving (STW @ S_t) x = b. b: (n_bottom, H)."""
        def matvec(v):
            return STW @ (self.S_t @ v)

        x = torch.zeros_like(b)
        r = b - matvec(x)
        p = r.clone()
        rs_old = (r * r).sum(dim=0, keepdim=True)
        for _ in range(self.cg_iters):
            Ap = matvec(p)
            denom = (p * Ap).sum(dim=0, keepdim=True).clamp(min=1e-12)
            alpha = rs_old / denom
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = (r * r).sum(dim=0, keepdim=True)
            beta = rs_new / rs_old.clamp(min=1e-12)
            p = r + beta * p
            rs_old = rs_new
        return x

    def forward(self, pred_all: torch.Tensor) -> torch.Tensor:
        """pred_all : (n_all, H) = S @ pred_bottom.  Returns y~ : (n_all, H)."""
        w_diag = self._w_diag()                     # (n_all,)
        STW = self.S_t.T * w_diag.unsqueeze(0)       # (n_bottom, n_all) == Sᵀ W
        rhs = STW @ pred_all                          # (n_bottom, H)    == Sᵀ W ŷ

        if self.solver == 'cholesky':
            STWS = STW @ self.S_t                      # (n_bottom, n_bottom)
            L = torch.linalg.cholesky(STWS)
            x = torch.cholesky_solve(rhs, L)
        else:
            x = self._cg_solve(STW, rhs)

        return self.S_t @ x                            # (n_all, H)


class LearnedMinTLoss(nn.Module):
    """
    Stage-2 loss for recon_method='learned_mint'.

    WRMSSE-style per-level loss (same per-level / d^2 normalisation as
    reconciliation_losses.WRMSSESurrogateLoss) computed on the
    LearnedMinTProjection's coherent output ỹ, rather than on the raw
    aggregated forecast S@pred_bottom.
    """

    def __init__(
        self,
        S_t: torch.Tensor,
        level_idx_arrays: list,
        denominators_sq: torch.Tensor,
        tying: str = 'level',
        solver: str = 'cg',
        cg_iters: int = 15,
    ):
        super().__init__()
        self.projection = LearnedMinTProjection(
            S_t, tying=tying, level_idx_arrays=level_idx_arrays,
            solver=solver, cg_iters=cg_iters,
        )
        self.register_buffer('S_t', S_t)
        self.register_buffer('denominators_sq', denominators_sq.clamp(min=1e-8))
        self.level_idx_arrays = level_idx_arrays
        self.n_levels = len(level_idx_arrays)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        y_tilde  = self.projection(pred_all)
        true_all = self.S_t @ true_bottom

        total = y_tilde.new_zeros(())
        for idxs in self.level_idx_arrays:
            if idxs.numel() == 0:
                continue
            idx = idxs.to(y_tilde.device)
            d2 = self.denominators_sq[idx].unsqueeze(1)
            mse = (y_tilde[idx] - true_all[idx]).pow(2)
            total = total + (mse / d2).mean()
        return total / max(self.n_levels, 1)
