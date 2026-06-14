"""
Mamba with Differentiable Hierarchical Reconciliation.

Extends MambaGlobalModel with a two-stage training procedure:

  Stage 1 — Standard pre-training (inherited from MambaGlobalModel):
    Minimise MSE on bottom-level sliding-window forecasts.

  Stage 2 — Reconciliation fine-tuning:
    At each epoch, perform a single full-dataset forward pass over the last
    SEQ_LEN days of training data for ALL n_bottom series simultaneously.
    Aggregate the bottom-level predictions via the summing matrix S:

        ŷ_all = S @ ŷ_bottom                   (differentiable, fixed S)

    Then compute a per-level loss comparing ŷ_all against the true
    validation-period aggregates:

        L_recon = Σ_l  MSE(log1p(ŷ_all[level l]), log1p(y_all[level l]))

    log1p is used for scale-invariance across hierarchy levels (total national
    sales vs individual item sales differ by ~4 orders of magnitude).

    Gradients flow back through S (a constant linear map) into the Mamba
    parameters, teaching the model to produce bottom-level forecasts whose
    *aggregated* values are accurate — a property not enforced by standard MSE.

Design note on the reconciliation loss
---------------------------------------
The standard MinTrace-WLS formula post-processes *fixed* base forecasts.
Here, we differentiate *through* the projection to update the model weights
so that aggregate accuracy is built into the base forecasts before any
post-hoc reconciliation is applied.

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
import torch.nn.functional as F

from .mamba_global import MambaGlobalModel
from .ssm_base import SEQ_LEN

logger = logging.getLogger(__name__)


class MambaDiffReconModel(MambaGlobalModel):
    """
    Mamba with differentiable hierarchical reconciliation.

    Additional constructor args vs MambaGlobalModel:
      None — everything is read from config['models']['mamba_recon'].

    Additional fit() kwargs:
      S_matrix     : scipy.sparse CSR matrix (n_all × n_bottom)
      series_order : dict with 'bottom' (list of n_bottom series IDs in S-column order)
                     and 'all' (list of n_all series IDs in S-row order)
    """

    def __init__(self, config: dict):
        # Read from mamba_recon section; fall back to mamba_global defaults
        cfg_recon = config.get('models', {}).get('mamba_recon', {})
        cfg_mamba = config.get('models', {}).get('mamba_global', {})
        cfg       = {**cfg_mamba, **cfg_recon}   # recon overrides mamba defaults

        # Inject merged config under mamba_global so parent __init__ reads it
        config = dict(config)
        config.setdefault('models', {})
        config['models'] = dict(config['models'])
        config['models']['mamba_global'] = cfg

        super().__init__(config)

        self.pre_epochs   = cfg_recon.get('pre_epochs',  cfg.get('epochs', 30))
        self.recon_epochs = cfg_recon.get('recon_epochs', 10)
        self.recon_alpha  = cfg_recon.get('recon_alpha',  0.5)
        self.epochs       = self.pre_epochs  # parent trains for pre_epochs

    # ── fit ───────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None,
            S_matrix=None, series_order: dict = None, **kwargs):
        """
        Parameters
        ----------
        train_df / val_df : columns 'id', 'date', 'sales' (or full features_df)
        S_matrix          : scipy sparse (n_all × n_bottom) — the summing matrix
        series_order      : {'bottom': [...], 'all': [...]} canonical ID orderings
        """
        # ── Stage 1: standard pre-training ───────────────────────────────────
        logger.info("Stage 1: Mamba pre-training with standard MSE loss …")
        super().fit(train_df, val_df)  # sets self.net, self.scales_, self.history_

        if S_matrix is None or series_order is None:
            logger.warning(
                "S_matrix / series_order not supplied; skipping reconciliation stage."
            )
            return

        # ── Stage 2: reconciliation fine-tuning ──────────────────────────────
        logger.info(
            f"Stage 2: differentiable reconciliation fine-tuning "
            f"({self.recon_epochs} epochs, α={self.recon_alpha}) …"
        )
        self._reconciliation_finetune(train_df, val_df, S_matrix, series_order)

    # ── reconciliation fine-tuning ────────────────────────────────────────────
    def _reconciliation_finetune(self, train_df, val_df, S_matrix, series_order):
        """
        Stage-2 training.

        At each epoch:
          1. Full forward pass on the last SEQ_LEN days of train data
             for ALL bottom-level series → ŷ_bottom  (n_bottom, H), normalised.
          2. Convert to original scale.
          3. Aggregate via S: ŷ_all = S_t @ ŷ_bottom_orig.
          4. Compare with true_all = S_t @ true_bottom_orig (val actuals).
          5. Hierarchical loss = MSE(log1p(ŷ_all), log1p(true_all)).
          6. Backprop, update.
        """
        bottom_ids = series_order['bottom']   # canonical column order of S
        n_bottom   = len(bottom_ids)
        H          = self.horizon

        # ── Build S tensor ────────────────────────────────────────────────────
        S_dense   = S_matrix.toarray().astype(np.float32)   # (n_all, n_bottom)
        S_tensor  = torch.tensor(S_dense, device=self.device)

        # ── Build scale tensor (same order as bottom_ids) ─────────────────────
        scales_arr = np.array(
            [self.scales_.get(uid, 1.0) for uid in bottom_ids], dtype=np.float32
        )
        scales_t = torch.tensor(scales_arr, device=self.device)  # (n_bottom,)

        # ── Prepare context: last SEQ_LEN of train-only for each bottom series ─
        needed    = ['id', 'date', 'sales']
        train_only = train_df[needed].copy()
        train_only['date'] = pd.to_datetime(train_only['date'])

        ctx_arr = np.zeros((n_bottom, SEQ_LEN), dtype=np.float32)
        for i, uid in enumerate(bottom_ids):
            scale = self.scales_.get(uid, 1.0)
            hist  = (
                train_only[train_only['id'] == uid]
                .sort_values('date')['sales']
                .values.astype(np.float32)
            )
            if len(hist) < SEQ_LEN:
                hist = np.concatenate(
                    [np.zeros(SEQ_LEN - len(hist), dtype=np.float32), hist]
                )
            ctx_arr[i] = hist[-SEQ_LEN:] / scale

        X_ctx = torch.tensor(ctx_arr, device=self.device).unsqueeze(-1)  # (n_b, L, 1)

        # ── Prepare val targets: first H steps of val period ──────────────────
        val_only = (val_df[needed].copy() if val_df is not None
                    else train_df[needed].copy())
        val_only['date'] = pd.to_datetime(val_only['date'])
        # Sort dates once for all series
        val_dates_global = sorted(val_only['date'].unique())[:H]

        true_arr = np.zeros((n_bottom, H), dtype=np.float32)
        for i, uid in enumerate(bottom_ids):
            scale = self.scales_.get(uid, 1.0)
            sub   = val_only[val_only['id'] == uid].sort_values('date')
            vals  = sub['sales'].values.astype(np.float32)[:H]
            if len(vals) < H:
                vals = np.concatenate([vals, np.zeros(H - len(vals), dtype=np.float32)])
            true_arr[i] = vals / scale

        Y_true = torch.tensor(true_arr, device=self.device)  # (n_b, H) normalised

        # Precompute true aggregates in original scale once (fixed target)
        true_bottom_orig = Y_true * scales_t.unsqueeze(-1)   # (n_b, H)
        true_all_orig    = S_tensor @ true_bottom_orig        # (n_all, H)
        true_all_log1p   = torch.log1p(true_all_orig.clamp(min=0))

        # ── Fine-tuning loop ──────────────────────────────────────────────────
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr * 0.1, weight_decay=1e-4
        )

        self.net.train()
        for epoch in range(self.recon_epochs):
            opt.zero_grad()

            # Forward on all bottom series in one batch
            pred_bottom_n    = self.net(X_ctx)                           # (n_b, H)
            pred_bottom_orig = pred_bottom_n * scales_t.unsqueeze(-1)    # (n_b, H)
            pred_all_orig    = S_tensor @ pred_bottom_orig               # (n_all, H)
            pred_all_log1p   = torch.log1p(pred_all_orig.clamp(min=0))

            recon_loss = F.mse_loss(pred_all_log1p, true_all_log1p)
            recon_loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
            opt.step()

            logger.info(
                f"  Recon epoch {epoch+1}/{self.recon_epochs} | "
                f"recon_loss={recon_loss.item():.5f}"
            )

        logger.info("Reconciliation fine-tuning complete.")
