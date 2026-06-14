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
sharq_inspired). Methods in _LEVEL_STATS_METHODS additionally require
hierarchy_levels (passed to fit()) to compute per-level statistics.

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

logger = logging.getLogger(__name__)

_LEVEL_STATS_METHODS = frozenset({'levelwise_wls', 'levelwise', 'sharq_inspired', 'wrmsse'})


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
        super().__init__({'models': {'mamba_global': cfg}})

        self.pre_epochs = int(cfg_recon.get('pre_epochs', self.epochs))
        self.recon_epochs = int(cfg_recon.get('recon_epochs', 10))
        self.recon_alpha = float(cfg_recon.get('recon_alpha', 0.5))

        recon_method = cfg_recon.get('recon_method', 'diff_mint_log')
        if recon_method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported recon_method={recon_method}. Choose from: {sorted(SUPPORTED_METHODS)}")
        self.recon_method = recon_method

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

        if self.recon_method in _LEVEL_STATS_METHODS and hierarchy_levels is None:
            raise ValueError(f'recon_method={self.recon_method} requires hierarchy_levels. Pass hierarchy_levels to fit().')

        level_idx_arrays, level_stats_dict = None, None
        if self.recon_method in _LEVEL_STATS_METHODS:
            level_idx_arrays, level_stats_dict = self._compute_level_stats(train_df, S_matrix, series_order, hierarchy_levels)

        loss_fn = build_reconciliation_loss(self.recon_method, S_tensor, level_idx_arrays, level_stats_dict).to(self.device)

        params = list(self.net.parameters())
        if self.recon_method == 'erm':
            params = params + loss_fn.erm_params()
        opt = torch.optim.AdamW(params, lr=self.lr * 0.1, weight_decay=0.0001)

        self.net.train()
        for epoch in range(self.recon_epochs):
            opt.zero_grad()
            pred_n = self.net(X_ctx)
            pred_orig = pred_n * scales_t.unsqueeze(-1)
            loss = loss_fn(pred_orig, true_bottom_orig)
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()
            logger.info(f'  Recon epoch {epoch + 1}/{self.recon_epochs} | method={self.recon_method} | loss={loss.item():.5f}')

        logger.info('Reconciliation fine-tuning complete.')
