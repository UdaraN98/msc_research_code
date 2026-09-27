"""
Mamba with Differentiable Hierarchical Reconciliation.

Extends MambaGlobalModel with a two-stage training procedure:

  Stage 1 — Standard pre-training (inherited from MambaGlobalModel):
    Minimise MSE on bottom-level sliding-window forecasts.

  Stage 2 — Reconciliation fine-tuning:
    At each epoch, run the pre-trained network on the most recent SEQ_LEN
    days of history for every bottom-level series in a single forward pass,
    project the resulting forecasts up to every level of the hierarchy via
    the summing matrix S, and minimise a reconciliation loss (selected by
    recon_method) between the projected forecasts and the projected
    validation-period actuals. Gradients flow back through S into the
    shared network weights, so Stage 2 nudges the whole model towards
    forecasts that are coherent across the hierarchy — not just accurate at
    the bottom level.

recon_method selects one of SUPPORTED_METHODS from reconciliation_losses
(diff_mint_log, wrmsse, levelwise, projection_ols, erm, levelwise_wls,
sharq_inspired, learned_mint). Methods in _LEVEL_STATS_METHODS additionally
require hierarchy_levels (passed to fit()) to compute per-level statistics.

References
----------
Gu & Dao "Mamba." ICLR 2024.
Wickramasuriya et al. "Optimal Forecast Reconciliation." JASA 2019.
"""

import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .mamba_global import MambaGlobalModel
from .ssm_base import SEQ_LEN
from .reconciliation_losses import SUPPORTED_METHODS, build_reconciliation_loss, compute_level_stats
from ..losses import tweedie_nll

logger = logging.getLogger(__name__)

_LEVEL_STATS_METHODS = frozenset({'levelwise_wls', 'levelwise', 'sharq_inspired', 'wrmsse',
                                   'composite_tweedie', 'learned_mint'})
# composite_tweedie is handled entirely in _reconciliation_finetune; not in the loss factory
_ALL_METHODS = SUPPORTED_METHODS | {'composite_tweedie'}


def assert_finite_loss(loss, epoch: int, total_epochs: int, method: str) -> None:
    """Refuse to train through a non-finite Stage-2 loss.

    A NaN or inf loss poisons every weight on the next ``opt.step()``, and
    ``predict()`` then writes an all-empty forecast CSV. Downstream that is
    indistinguishable from missing data: the accumulation step globs it back
    in and the results table carries it as an ordinary row. Four of ten
    variants entered the table that way in the first regeneration attempt, so
    this has to raise rather than warn.
    """
    if not torch.isfinite(loss):
        raise RuntimeError(
            f'Stage-2 loss is non-finite ({loss.item()}) at epoch '
            f'{epoch}/{total_epochs}, method={method}. Refusing to continue: '
            'the resulting weights emit NaN forecasts, which score as missing '
            'data rather than as a failed run.'
        )


class MambaDiffReconModel(MambaGlobalModel):
    """
    Mamba with differentiable hierarchical reconciliation.

    Additional constructor args vs MambaGlobalModel:
      None — everything is read from config['models']['mamba_recon'].

    Additional fit() kwargs:
      S_matrix         : scipy.sparse CSR matrix (n_all x n_bottom)
      series_order     : dict {'bottom': [...], 'all': [...]}
      hierarchy_levels : dict {'Level_1': [...], ..., 'Level_12': [...]}
                         required when recon_method is one of
                         _LEVEL_STATS_METHODS.
    """

    def __init__(self, config: dict):
        cfg_recon = config.get('models', {}).get('mamba_recon', {})
        cfg_mamba = config.get('models', {}).get('mamba_global', {})
        cfg = dict(cfg_mamba)
        cfg.setdefault('epochs', cfg_recon.get('pre_epochs', 30))
        # scan_mode/scan_chunk affect only *how* the (numerically equivalent)
        # recurrence is computed, not learned weights, so mamba_recon may
        # override them independently of mamba_global (e.g. to avoid the
        # full n_bottom-batch, gradient-tracked Stage-2 forward pass OOMing
        # under scan_mode="parallel" — see README Phase 0 MPS findings).
        if 'scan_mode' in cfg_recon:
            cfg['scan_mode'] = cfg_recon['scan_mode']
        if 'scan_chunk' in cfg_recon:
            cfg['scan_chunk'] = cfg_recon['scan_chunk']
        # SSMGlobalBase.__init__ reads loss/conditioning/train/inference/... from
        # the TOP LEVEL of config, not from models.mamba_global.  Forward every
        # top-level section through rather than an allow-list: an allow-list
        # silently drops any section added later (conditioning.hier_film hit
        # exactly this in Exp F3, and inference.phase_aligned would have been
        # next), and the failure mode is a flag that reads as set but never
        # reaches the instance.
        forwarded = {k: v for k, v in config.items() if k != 'models'}
        forwarded['models'] = {'mamba_global': cfg}
        super().__init__(forwarded)

        self.pre_epochs = int(cfg_recon.get('pre_epochs', self.epochs))
        self.recon_epochs = int(cfg_recon.get('recon_epochs', 10))
        self.recon_alpha = float(cfg_recon.get('recon_alpha', 0.5))

        recon_method = cfg_recon.get('recon_method', 'diff_mint_log')
        if recon_method not in _ALL_METHODS:
            raise ValueError(
                f"Unsupported recon_method={recon_method}. "
                f"Choose from: {sorted(_ALL_METHODS)}"
            )
        self.recon_method   = recon_method
        self.recon_lambda   = float(cfg_recon.get('recon_lambda',  1.0))
        self.calibrate_lambda = bool(cfg_recon.get('calibrate_lambda', False))

        # learned_mint (Exp F1) — solver defaults to None here so the factory
        # can pick cholesky/cg based on self.device (set by SSMGlobalBase.__init__).
        self.mint_w_tying = cfg_recon.get('mint_w_tying', 'level')
        self.mint_solver  = cfg_recon.get('mint_solver', None)
        self.cg_iters     = int(cfg_recon.get('cg_iters', 15))

    def fit(self, train_df, val_df=None, S_matrix=None, series_order=None, hierarchy_levels=None, **kwargs):
        """
        Parameters
        ----------
        train_df / val_df : columns 'id', 'date', 'sales'
        S_matrix          : scipy sparse (n_all x n_bottom)
        series_order      : {'bottom': [...], 'all': [...]}
        hierarchy_levels  : {'Level_1': [...], ..., 'Level_12': [...]}
                            Required for wrmsse / levelwise / levelwise_wls
                            / sharq_inspired.
        """
        logger.info('Stage 1: Mamba pre-training with standard MSE loss …')
        if self.pre_epochs == 0:
            if self.net is None or not self.scales_:
                raise RuntimeError(
                    'pre_epochs=0 requires pre-initialised net and scales_. '
                    'Copy from a trained MambaGlobalModel before calling fit().'
                )
            logger.info('Stage 1 skipped (pre_epochs=0) — using provided weights.')
        else:
            super().fit(train_df, val_df, **kwargs)

        if S_matrix is None or series_order is None:
            logger.warning('S_matrix / series_order not supplied — skipping reconciliation stage.')
            return self.history_

        needed = ('id', 'date', 'sales')
        dfs = [train_df[[*needed]]]
        if val_df is not None:
            dfs.append(val_df[[*needed]])
        combined = pd.concat(dfs, ignore_index=True)
        combined['date'] = pd.to_datetime(combined['date'])
        combined = combined.sort_values(['id', 'date'])

        logger.info(f'Stage 2: reconciliation fine-tuning ({self.recon_epochs} epochs, method={self.recon_method}) …')
        self._reconciliation_finetune(combined, val_df, S_matrix, series_order, hierarchy_levels)

        return self.history_

    def _build_recon_context(self, train_df, bottom_ids) -> torch.Tensor:
        """
        Build context tensor for the reconciliation forward pass.

        Returns
        -------
        X_ctx : (n_bottom, SEQ_LEN, input_dim) float32 tensor on self.device
                Raw mode: input_dim=1 (normalised sales only).
                Feature mode: input_dim=23 (overridden in MambaReconFeatModel).
        """
        n_bottom = len(bottom_ids)
        ctx_arr = np.zeros((n_bottom, SEQ_LEN, 1), dtype=np.float32)

        needed = ('id', 'date', 'sales')
        train_only = train_df[[*needed]].copy()
        train_only['date'] = pd.to_datetime(train_only['date'])

        for i, uid in enumerate(bottom_ids):
            scale = self.scales_.get(uid, 1.0)
            hist = train_only[train_only['id'] == uid].sort_values('date')['sales'].values.astype(np.float32) / scale
            if len(hist) < SEQ_LEN:
                hist = np.concatenate([np.zeros(SEQ_LEN - len(hist), dtype=np.float32), hist])
            ctx_arr[i, :, 0] = hist[-SEQ_LEN:]

        return torch.tensor(ctx_arr).to(device=self.device)

    def _compute_level_stats(self, train_df, S_matrix, series_order, hierarchy_levels) -> tuple:
        """
        Build level_idx_arrays and level_stats from training data.

        Uses sparse S @ train_mat_bottom to get per-aggregate-series actuals,
        then calls reconciliation_losses.compute_level_stats().
        """
        logger.info('Computing level statistics for reconciliation loss …')
        bottom_ids = series_order['bottom']
        all_ids = series_order['all']

        pivot = (
            train_df[['id', 'date', 'sales']]
            .assign(date=lambda df: pd.to_datetime(df['date']))
            .pivot_table(index='id', columns='date', values='sales', fill_value=0.0)
            .reindex(index=bottom_ids)
            .fillna(0.0)
        )
        train_mat_b = pivot.values.astype(np.float64)
        train_A = S_matrix.dot(train_mat_b)

        return compute_level_stats(train_A, hierarchy_levels, all_ids, device=str(self.device))

    @staticmethod
    def _grad_norm(loss_term: torch.Tensor, params: list) -> float:
        """Compute L2 norm of gradients of loss_term w.r.t. params (graph retained)."""
        gs = torch.autograd.grad(
            loss_term, params, retain_graph=True, allow_unused=True
        )
        return float(sum(g.norm().item() ** 2 for g in gs if g is not None) ** 0.5)

    def _reconciliation_finetune(self, train_df, val_df, S_matrix, series_order, hierarchy_levels):
        bottom_ids = series_order['bottom']
        n_bottom = len(bottom_ids)
        H = self.horizon

        S_dense = S_matrix.toarray().astype(np.float32)
        S_tensor = torch.tensor(S_dense, device=self.device)

        scales_arr = np.array([self.scales_.get(uid, 1.0) for uid in bottom_ids], dtype=np.float32)
        scales_t = torch.tensor(scales_arr, device=self.device)

        X_ctx = self._build_recon_context(train_df, bottom_ids)

        needed = ('id', 'date', 'sales')
        val_only = val_df[[*needed]].copy()
        val_only['date'] = pd.to_datetime(val_only['date'])

        true_arr = np.zeros((n_bottom, H), dtype=np.float32)
        for i, uid in enumerate(bottom_ids):
            sub = val_only[val_only['id'] == uid].sort_values('date')
            vals = sub['sales'].values.astype(np.float32)
            if len(vals) < H:
                vals = np.concatenate([vals, np.zeros(H - len(vals), dtype=np.float32)])
            true_arr[i] = vals[:H]
        true_bottom_orig = torch.tensor(true_arr, device=self.device)

        # Stage-2's context is the train tail and its TARGET is the validation
        # window, so the network needs that window's calendar.  Omitting it
        # zeroes the covariate head the backbone was trained with, and Stage-2
        # then tunes the shared weights to compensate for a correction that
        # reappears at predict() time.
        self._recon_fut_cov = None
        if getattr(self, 'future_cov_enabled', False) and self.future_cov_ is not None:
            vdates = np.sort(pd.to_datetime(val_only['date']).unique())[:H]
            fc = self.future_cov_.rows_for(np.asarray(vdates))
            self._recon_fut_cov = (
                torch.tensor(fc, dtype=torch.float32, device=self.device)
                .unsqueeze(0).expand(n_bottom, -1, -1)
            )
            logger.info(f'  Stage-2 future covariates: {fc.shape}')

        if self.recon_method in _LEVEL_STATS_METHODS and hierarchy_levels is None:
            raise ValueError(
                f'recon_method={self.recon_method} requires hierarchy_levels. '
                'Pass hierarchy_levels to fit().'
            )

        level_idx_arrays, level_stats_dict = None, None
        if self.recon_method in _LEVEL_STATS_METHODS:
            level_idx_arrays, level_stats_dict = self._compute_level_stats(
                train_df, S_matrix, series_order, hierarchy_levels
            )

        is_composite = self.recon_method == 'composite_tweedie'

        if not is_composite:
            loss_fn = build_reconciliation_loss(
                self.recon_method, S_tensor, level_idx_arrays, level_stats_dict,
                mint_w_tying=self.mint_w_tying, mint_solver=self.mint_solver,
                cg_iters=self.cg_iters,
            ).to(self.device)
        else:
            loss_fn = None  # handled inline below
            denom_sq = level_stats_dict['denominators_sq']  # (n_all,)

        params = list(self.net.parameters())
        if self.recon_method == 'erm':
            params = params + loss_fn.erm_params()
        elif self.recon_method == 'learned_mint':
            params = params + list(loss_fn.projection.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr * 0.1, weight_decay=0.0001)

        # ── λ calibration pass (composite_tweedie only) ──────────────────────
        if is_composite and self.calibrate_lambda:
            self.net.train()
            _fkw = ({'future_cov': self._recon_fut_cov}
                    if self._recon_fut_cov is not None else {})
            pred_n_c = self.net(X_ctx, **_fkw)
            true_norm_c = true_bottom_orig / scales_t.unsqueeze(-1).clamp(min=1e-8)
            tw_c = tweedie_nll(pred_n_c, true_norm_c, p=self.tweedie_p)
            mu_c = torch.exp(pred_n_c.clamp(-30, 15)) * scales_t.unsqueeze(-1)
            mu_agg_c   = S_tensor @ mu_c
            true_agg_c = S_tensor @ true_bottom_orig
            rc_c = pred_n_c.new_zeros(())
            for l_idxs in level_idx_arrays:
                if l_idxs.numel() == 0:
                    continue
                l_idx = l_idxs.to(self.device)
                d2 = denom_sq[l_idx].unsqueeze(1)
                rc_c = rc_c + ((mu_agg_c[l_idx] - true_agg_c[l_idx]) ** 2 / d2).mean()
            rc_c = rc_c / max(len(level_idx_arrays), 1)
            g_tw = self._grad_norm(tw_c, params)
            g_rc = self._grad_norm(rc_c, params)
            suggested = g_tw / max(g_rc, 1e-10)
            logger.info(
                f'  λ calibration: ‖∇tweedie‖={g_tw:.4f}  '
                f'‖∇recon‖={g_rc:.4f}  →  suggested λ = {suggested:.4f}'
            )
            opt.zero_grad()  # clear calibration grads

        # ── Main recon fine-tuning loop ───────────────────────────────────────
        self.net.train()
        for epoch in range(self.recon_epochs):
            opt.zero_grad()
            _fkw = ({'future_cov': self._recon_fut_cov}
                    if self._recon_fut_cov is not None else {})
            pred_n = self.net(X_ctx, **_fkw)

            if is_composite:
                # Tweedie bottom-level term (normalized scale)
                true_norm = true_bottom_orig / scales_t.unsqueeze(-1).clamp(min=1e-8)
                tweedie_t = tweedie_nll(pred_n, true_norm, p=self.tweedie_p)

                # Level-MSE recon term (original scale, weighted by 1/d²_i)
                mu_orig  = torch.exp(pred_n.clamp(-30, 15)) * scales_t.unsqueeze(-1)
                mu_agg   = S_tensor @ mu_orig           # (n_all, H)
                true_agg = S_tensor @ true_bottom_orig  # (n_all, H)
                recon_t  = pred_n.new_zeros(())
                for l_idxs in level_idx_arrays:
                    if l_idxs.numel() == 0:
                        continue
                    l_idx = l_idxs.to(self.device)
                    d2    = denom_sq[l_idx].unsqueeze(1)
                    recon_t = recon_t + ((mu_agg[l_idx] - true_agg[l_idx]) ** 2 / d2).mean()
                recon_t = recon_t / max(len(level_idx_arrays), 1)

                loss = tweedie_t + self.recon_lambda * recon_t
                logger.info(
                    f'  Recon epoch {epoch + 1}/{self.recon_epochs} '
                    f'| tweedie={tweedie_t.item():.5f} '
                    f'| recon={recon_t.item():.5f} '
                    f'| total={loss.item():.5f}'
                )
            else:
                # Standard recon methods: rescale pred to original scale first
                if self.loss_type == 'tweedie':
                    pred_orig = torch.exp(pred_n.clamp(-30, 15)) * scales_t.unsqueeze(-1)
                else:
                    pred_orig = pred_n * scales_t.unsqueeze(-1)
                loss = loss_fn(pred_orig, true_bottom_orig)
                logger.info(
                    f'  Recon epoch {epoch + 1}/{self.recon_epochs} '
                    f'| method={self.recon_method} | loss={loss.item():.5f}'
                )

            assert_finite_loss(loss, epoch + 1, self.recon_epochs, self.recon_method)

            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()

        logger.info('Reconciliation fine-tuning complete.')
