"""
Differentiable reconciliation loss functions for hierarchical time-series.

All loss modules have the same interface:

    loss_fn(pred_bottom, true_bottom) -> scalar tensor

where
    pred_bottom : (n_bottom, H)  — model output in original (un-normalised) scale
    true_bottom : (n_bottom, H)  — ground truth in original (un-normalised) scale

Every loss projects bottom-level series up to the full hierarchy via the
summing matrix S (dense, (n_all, n_bottom)):

    y_all = S @ y_bottom

and then compares ``S @ pred_bottom`` against ``S @ true_bottom`` at one or
more levels of the hierarchy.  ``compute_level_stats`` precomputes the
per-series and per-level statistics (training-set MASE-style denominators
and variances) that several of the losses normalise by, and
``build_reconciliation_loss`` is the single factory used by the Mamba
reconciliation models to instantiate the configured loss.

Supported methods (see SUPPORTED_METHODS)
------------------------------------------
diff_mint_log    — log1p-MSE across the full hierarchy (original method)
wrmsse           — differentiable WRMSSE surrogate
levelwise        — per-level MSE normalised by per-level variance
projection_ols   — MinT/OLS-style orthogonal projection
erm              — learnable reconciliation matrix G (Empirical Risk Min.)
levelwise_wls    — per-series MSE weighted by 1/d^2_i (WLS-style)
sharq_inspired   — per-level MAE normalised by per-level variance
learned_mint     — coherence-guaranteed MinT projection w/ learned per-level
                   or per-node weighting (see learned_mint.py)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_METHODS = frozenset({
    'wrmsse', 'erm', 'levelwise_wls', 'projection_ols',
    'diff_mint_log', 'levelwise', 'sharq_inspired', 'learned_mint',
})


# ─────────────────────────────────────────────────────────────────────────────
#  Loss modules
# ─────────────────────────────────────────────────────────────────────────────

class DiffMintLogLoss(nn.Module):
    """
    log1p-MSE across the full hierarchy (original mamba_recon method).

    log1p gives scale-invariance: national-level series (millions of units)
    and item-store series (single units) contribute comparably to the
    gradient.

        L = MSE(log1p(relu(S @ pred_bottom)), log1p(S @ true_bottom))
    """

    def __init__(self, S_t: torch.Tensor):
        super().__init__()
        self.register_buffer('S_t', S_t)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        true_all = self.S_t @ true_bottom
        return F.mse_loss(torch.log1p(pred_all.clamp(min=0)), torch.log1p(true_all))


class WRMSSESurrogateLoss(nn.Module):
    """
    Differentiable WRMSSE surrogate — directly aligned with the M5 metric.

    Official WRMSSE (un-weighted variant for PGDip scope):
        (1/12) Sum_l (1/n_l) Sum_{i in l}  sqrt(MSE_il / d^2_il)

    Differentiable surrogate (replaces sqrt with identity so gradients stay
    well-behaved near zero):
        (1/n_levels) Sum_l (1/n_l) Sum_{i in l}  MSE_il / d^2_il

    where d^2_i is the per-series MASE-style denominator (mean squared
    first difference of the training actuals), from
    ``compute_level_stats``.
    """

    def __init__(self, S_t: torch.Tensor, level_idx_arrays, denominators_sq: torch.Tensor):
        super().__init__()
        self.register_buffer('S_t', S_t)
        self.register_buffer('denominators_sq', denominators_sq.clamp(min=1e-8))
        self.level_idx_arrays = level_idx_arrays
        self.n_levels = len(level_idx_arrays)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        true_all = self.S_t @ true_bottom
        total = pred_all.new_zeros(())
        for idxs in self.level_idx_arrays:
            if idxs.numel() == 0:
                continue
            idx = idxs.to(pred_all.device)
            d2 = self.denominators_sq[idx].unsqueeze(1)
            mse = (pred_all[idx] - true_all[idx]).pow(2)
            total = total + (mse / d2).mean()
        return total / max(self.n_levels, 1)


class LevelWiseLoss(nn.Module):
    """
    Per-level MSE normalised by per-level training variance.

        L = (1/n_levels) Sum_l  MSE_l / var_l

    where MSE_l is the MSE over all series and horizon steps at level l,
    and var_l is the variance of the training actuals at level l.
    """

    def __init__(self, S_t: torch.Tensor, level_idx_arrays, level_vars: torch.Tensor):
        super().__init__()
        self.register_buffer('S_t', S_t)
        self.register_buffer('level_vars', level_vars.clamp(min=1e-8))
        self.level_idx_arrays = level_idx_arrays
        self.n_levels = len(level_idx_arrays)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        true_all = self.S_t @ true_bottom
        total = pred_all.new_zeros(())
        for k, idxs in enumerate(self.level_idx_arrays):
            if idxs.numel() == 0:
                continue
            idx = idxs.to(pred_all.device)
            mse_l = F.mse_loss(pred_all[idx], true_all[idx])
            total = total + mse_l / self.level_vars[k]
        return total / max(self.n_levels, 1)


class ProjectionOLSLoss(nn.Module):
    """
    MinT/OLS-style orthogonal projection reconciliation.

        P = S (S'S)^-1 S'
        L = MSE(P @ (S @ pred_bottom), S @ true_bottom)

    P projects the full-hierarchy forecasts onto the coherent subspace
    spanned by the columns of S (the set of forecasts consistent with some
    bottom-level forecast). Unlike ERM, P is fixed (not learned).
    """

    def __init__(self, S_t: torch.Tensor):
        super().__init__()
        STS = S_t.T @ S_t
        G_ols = torch.linalg.solve(STS, S_t.T)
        P = S_t @ G_ols
        self.register_buffer('S_t', S_t)
        self.register_buffer('P', P)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        pred_proj = self.P @ pred_all
        true_all = self.S_t @ true_bottom
        return F.mse_loss(pred_proj, true_all)


class ERMReconciliationLoss(nn.Module):
    """
    Empirical Risk Minimisation reconciliation with a learnable matrix G.

        pred_bottom_rec = G @ (S @ pred_bottom)
        L = MSE(S @ pred_bottom_rec, S @ true_bottom)

    G is initialised from the OLS reconciliation matrix (S'S)^-1 S' and then
    fine-tuned jointly with the network. Use ``erm_params()`` to add G to a
    separate optimiser param group (e.g. a higher learning rate).
    """

    def __init__(self, S_t: torch.Tensor):
        super().__init__()
        STS = S_t.T @ S_t
        G_ols = torch.linalg.solve(STS, S_t.T)
        self.register_buffer('S_t', S_t)
        self.G = nn.Parameter(G_ols.clone())

    def erm_params(self):
        """Return G as a parameter list for a separate optimiser param group."""
        return [self.G]

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        pred_bottom_rec = self.G @ pred_all
        pred_all_rec = self.S_t @ pred_bottom_rec
        true_all = self.S_t @ true_bottom
        return F.mse_loss(pred_all_rec, true_all)


class LevelWiseWLSLoss(nn.Module):
    """
    Weighted least squares over all series, weight w_i = 1/d^2_i (clipped
    to [0, 1e4]), averaged per level then across levels.

        L = (1/n_levels) Sum_l  mean_{i in l}( w_i * (pred_all_i - true_all_i)^2 )
    """

    def __init__(self, S_t: torch.Tensor, level_idx_arrays, wls_weights: torch.Tensor):
        super().__init__()
        self.register_buffer('S_t', S_t)
        self.register_buffer('wls_weights', wls_weights.clamp(min=0.0, max=10000.0))
        self.level_idx_arrays = level_idx_arrays
        self.n_levels = len(level_idx_arrays)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        true_all = self.S_t @ true_bottom
        total = pred_all.new_zeros(())
        for idxs in self.level_idx_arrays:
            if idxs.numel() == 0:
                continue
            idx = idxs.to(pred_all.device)
            w_l = self.wls_weights[idx].unsqueeze(1)
            sq_err = (pred_all[idx] - true_all[idx]).pow(2)
            total = total + (w_l * sq_err).mean()
        return total / max(self.n_levels, 1)


class SHARQInspiredLoss(nn.Module):
    """
    Per-level MAE (pinball loss at tau=0.5) normalised by per-level
    training variance.

        L = (1/n_levels) Sum_l  MAE_l / var_l
    """

    def __init__(self, S_t: torch.Tensor, level_idx_arrays, level_vars: torch.Tensor):
        super().__init__()
        self.register_buffer('S_t', S_t)
        self.register_buffer('level_vars', level_vars.clamp(min=1e-8))
        self.level_idx_arrays = level_idx_arrays
        self.n_levels = len(level_idx_arrays)

    def forward(self, pred_bottom: torch.Tensor, true_bottom: torch.Tensor) -> torch.Tensor:
        pred_all = self.S_t @ pred_bottom
        true_all = self.S_t @ true_bottom
        total = pred_all.new_zeros(())
        for k, idxs in enumerate(self.level_idx_arrays):
            if idxs.numel() == 0:
                continue
            idx = idxs.to(pred_all.device)
            mae_l = F.l1_loss(pred_all[idx], true_all[idx])
            total = total + mae_l / self.level_vars[k]
        return total / max(self.n_levels, 1)


# ─────────────────────────────────────────────────────────────────────────────
#  Statistics + factory
# ─────────────────────────────────────────────────────────────────────────────

def compute_level_stats(train_A: np.ndarray, hierarchy_levels: dict, all_ids, device: str = 'cpu'):
    """
    Precompute per-level and per-series statistics for the reconciliation losses.

    Parameters
    ----------
    train_A          : (n_all, n_train_days) — aggregated training actuals
                       (S @ bottom_training_matrix)
    hierarchy_levels : {'Level_1': [series_ids], ..., 'Level_12': [...]}
    all_ids          : canonical ordering of all n_all series (S row order)
    device           : torch device string

    Returns
    -------
    level_idx_arrays : list[LongTensor]  one index array per level, sorted L1..L12
    level_stats      : dict with keys:
        denominators_sq  (n_all,) — d^2_i = mean(diff(y_active_i)^2)
        level_vars       (n_levels,) — mean variance of training actuals per level
        wls_weights      (n_all,) — 1/d^2_i clipped to [0, 1e4]
    """
    all_to_i = {s: i for i, s in enumerate(all_ids)}

    sorted_keys = sorted(hierarchy_levels.keys(), key=lambda k: int(k.split('_')[1]))

    level_idx_arrays = []
    for lk in sorted_keys:
        idxs = [all_to_i[s] for s in hierarchy_levels[lk] if s in all_to_i]
        level_idx_arrays.append(torch.tensor(idxs, dtype=torch.long, device=device))

    n_all = len(all_ids)
    denom_sq = np.empty(n_all, dtype=np.float64)
    for i in range(n_all):
        y = train_A[i]
        active = np.flatnonzero(y > 0)
        if active.size < 2:
            denom_sq[i] = 1.0
        else:
            y_a = y[int(active[0]):]
            denom_sq[i] = max(float(np.mean(np.diff(y_a) ** 2)), 1e-08)

    denominators_sq = torch.tensor(denom_sq, dtype=torch.float32, device=device)
    wls_weights = (1.0 / denominators_sq).clamp(max=10000.0)

    level_var_list = []
    for idxs in level_idx_arrays:
        i_np = idxs.cpu().numpy()
        if len(i_np) == 0:
            level_var_list.append(1.0)
        else:
            v = float(np.var(train_A[i_np], axis=1).mean())
            level_var_list.append(max(v, 1.0))

    level_vars = torch.tensor(level_var_list, dtype=torch.float32, device=device)

    return level_idx_arrays, {
        'denominators_sq': denominators_sq,
        'level_vars': level_vars,
        'wls_weights': wls_weights,
    }


def build_reconciliation_loss(
    method: str, S_t: torch.Tensor, level_idx_arrays, level_stats: dict, **extra,
):
    """
    Factory: instantiate the reconciliation loss module for ``method``.

    **extra is only consumed by 'learned_mint' (mint_w_tying, mint_solver,
    cg_iters) — every other method ignores it, so existing call sites are
    unaffected.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown recon_method={method}. Supported: {sorted(SUPPORTED_METHODS)}")

    d = S_t.device

    def _idx(arrays):
        return [a.to(d) for a in arrays]

    if method == 'diff_mint_log':
        loss_fn = DiffMintLogLoss(S_t)
    elif method == 'wrmsse':
        loss_fn = WRMSSESurrogateLoss(S_t, _idx(level_idx_arrays), level_stats['denominators_sq'])
    elif method == 'levelwise':
        loss_fn = LevelWiseLoss(S_t, _idx(level_idx_arrays), level_stats['level_vars'])
    elif method == 'projection_ols':
        loss_fn = ProjectionOLSLoss(S_t)
    elif method == 'erm':
        loss_fn = ERMReconciliationLoss(S_t)
    elif method == 'levelwise_wls':
        loss_fn = LevelWiseWLSLoss(S_t, _idx(level_idx_arrays), level_stats['wls_weights'])
    elif method == 'learned_mint':
        from .learned_mint import LearnedMinTLoss
        solver = extra.get('mint_solver') or ('cholesky' if d.type == 'cuda' else 'cg')
        loss_fn = LearnedMinTLoss(
            S_t, _idx(level_idx_arrays), level_stats['denominators_sq'],
            tying=extra.get('mint_w_tying', 'level'),
            solver=solver,
            cg_iters=extra.get('cg_iters', 15),
        )
    else:  # sharq_inspired
        loss_fn = SHARQInspiredLoss(S_t, _idx(level_idx_arrays), level_stats['level_vars'])

    return loss_fn.to(d)
