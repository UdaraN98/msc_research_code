"""
Mamba + TreeScan cross-level state exchange (Experiment F2).

Stage 1 (pre_epochs): standard bottom-only MSE pretraining (inherited from
MambaDiffReconModel; typically skipped via cached mamba_global weights, the
same pattern the other mamba_recon_* variants use).

Stage T (treescan_epochs): the trained backbone is "grafted" onto a new,
TreeScan-capable MambaNet — matching weights copied over via
`load_state_dict(..., strict=False)`, the new TreeScanBlock starting at its
own identity-at-init — then jointly fine-tuned, one full-hierarchy window
(all n_all nodes, from a single time offset) per step, against a per-level
WRMSSE-style loss computed directly on the network's own all-level
predictions (no S @ pred_bottom projection needed — the network predicts
every level natively when apply_treescan=True).

Stage 2 (recon_epochs): unchanged Stage-2 output-projection reconciliation
(e.g. Exp F1's learned_mint), inherited from MambaDiffReconModel, operating
on the Stage-T-tuned backbone in the usual bottom-only forward mode.

predict() is intentionally NOT overridden: TreeScanBlock only activates
when apply_treescan=True is passed explicitly, and standard per-series
inference (SSMGlobalBase.predict) never does that. Stage T's effect on
inference flows entirely through the jointly-tuned shared weights, not
through TreeScanBlock firing at prediction time.
"""

import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .conditioning import build_level_idx
from .hierarchy_tree import build_hierarchy_tree
from .mamba_global import MambaGlobalModel
from .mamba_recon import MambaDiffReconModel
from .reconciliation_losses import compute_level_stats
from .ssm_base import SEQ_LEN

logger = logging.getLogger(__name__)


class MambaTreeScanModel(MambaDiffReconModel):
    def __init__(self, config: dict):
        super().__init__(config)
        cfg_recon = config.get('models', {}).get('mamba_recon', {})
        ts_cfg = cfg_recon.get('treescan', {})
        self.treescan_stage_enabled  = bool(ts_cfg.get('enabled', False))
        self.treescan_every_k_layers = int(ts_cfg.get('every_k_layers', 1))
        self.treescan_rounds_cfg     = int(ts_cfg.get('rounds', 1))
        self.treescan_n_windows      = int(ts_cfg.get('n_windows', 6))
        self.treescan_epochs         = int(ts_cfg.get('epochs', 5))
        self.treescan_lr             = float(ts_cfg.get('learning_rate', self.lr * 0.1))

    def fit(self, train_df, val_df=None, S_matrix=None, series_order=None,
            hierarchy_levels=None, **kwargs):
        logger.info('Stage 1: Mamba pre-training with standard MSE loss …')
        if self.pre_epochs == 0:
            if self.net is None or not self.scales_:
                raise RuntimeError(
                    'pre_epochs=0 requires pre-initialised net and scales_. '
                    'Copy from a trained MambaGlobalModel before calling fit().'
                )
            logger.info('Stage 1 skipped (pre_epochs=0) — using provided weights.')
        else:
            # MambaGlobalModel.fit (not MambaDiffReconModel.fit) — Stage 2 is
            # invoked explicitly below, after Stage T.
            MambaGlobalModel.fit(self, train_df, val_df, **kwargs)

        if S_matrix is None or series_order is None:
            logger.warning('S_matrix / series_order not supplied — skipping TreeScan + reconciliation.')
            return self.history_
        if self.treescan_stage_enabled and hierarchy_levels is None:
            raise ValueError('treescan.enabled=true requires hierarchy_levels. Pass it to fit().')

        needed = ('id', 'date', 'sales')
        dfs = [train_df[[*needed]]]
        if val_df is not None:
            dfs.append(val_df[[*needed]])
        combined = pd.concat(dfs, ignore_index=True)
        combined['date'] = pd.to_datetime(combined['date'])
        combined = combined.sort_values(['id', 'date'])

        if self.treescan_stage_enabled:
            logger.info(
                f'Stage T: TreeScan cross-level fine-tuning '
                f'({self.treescan_epochs} epochs x {self.treescan_n_windows} windows) …'
            )
            self._treescan_finetune(combined, S_matrix, series_order, hierarchy_levels)

        logger.info(f'Stage 2: reconciliation fine-tuning ({self.recon_epochs} epochs, method={self.recon_method}) …')
        self._reconciliation_finetune(combined, val_df, S_matrix, series_order, hierarchy_levels)

        return self.history_

    def _treescan_finetune(self, combined: pd.DataFrame, S_matrix, series_order, hierarchy_levels):
        bottom_ids = series_order['bottom']
        all_ids = series_order['all']
        H = self.horizon

        pivot = (
            combined.pivot_table(index='id', columns='date', values='sales', fill_value=0.0)
            .reindex(index=bottom_ids)
            .fillna(0.0)
        )
        window_dates = pivot.columns.to_numpy()      # date axis of all_mat
        bottom_mat = pivot.values.astype(np.float64)
        all_mat = S_matrix.dot(bottom_mat).astype(np.float32)   # (n_all, n_days)
        n_days = all_mat.shape[1]

        if n_days < SEQ_LEN + H:
            logger.warning('  Not enough days for a single TreeScan window — skipping Stage T.')
            return

        # Per-node scale: max daily aggregate value over available history,
        # analogous to SSMGlobalBase's per-bottom-series scale (self.scales_).
        agg_scale = np.clip(all_mat.max(axis=1), 1.0, None).astype(np.float32)  # (n_all,)

        # ── Graft TreeScan (+ hierarchy FiLM, Exp F3) onto the trained backbone ──
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(S_matrix)
        old_state = self.net.state_dict()
        self.treescan_tree = (parent_idx, child_offsets, child_indices)
        self.treescan_rounds = self.treescan_rounds_cfg

        level_idx_t = None
        if self.cond_hier_film:
            level_idx_t = build_level_idx(all_ids, hierarchy_levels).to(self.device)
            self.n_hierarchy_levels = int(level_idx_t.max().item()) + 1

        self.net = self._build_network().to(self.device)
        missing, unexpected = self.net.load_state_dict(old_state, strict=False)
        logger.info(
            f'  TreeScan graft: {len(missing)} new keys (treescan.*'
            + (', level_emb.*' if self.net.level_emb is not None else '')
            + f'), {len(unexpected)} unused old keys (expect 0)'
        )

        use_hier_film = self.net.level_emb is not None and level_idx_t is not None
        if use_hier_film:
            logger.info(f'  Hierarchy FiLM: enabled, n_levels={self.n_hierarchy_levels}')

        # ── Sample window offsets ────────────────────────────────────────────────
        max_start = n_days - SEQ_LEN - H
        n_windows = min(self.treescan_n_windows, max_start + 1)
        rng = np.random.default_rng(0)
        starts = rng.choice(max_start + 1, size=n_windows, replace=False)

        level_idx_arrays, level_stats = compute_level_stats(
            all_mat, hierarchy_levels, all_ids, device=str(self.device)
        )
        denom_sq = level_stats['denominators_sq']

        scale_t = torch.tensor(agg_scale, device=self.device).unsqueeze(-1)  # (n_all, 1)
        use_fcov = (getattr(self, 'future_cov_enabled', False)
                    and self.future_cov_ is not None)
        n_all_nodes = all_mat.shape[0]

        ctx_list, tgt_list, fcov_list = [], [], []
        for start in starts:
            ctx = all_mat[:, start:start + SEQ_LEN] / agg_scale[:, None]          # (n_all, SEQ_LEN)
            tgt = all_mat[:, start + SEQ_LEN:start + SEQ_LEN + H]                 # (n_all, H), original scale
            ctx_list.append(torch.tensor(ctx, device=self.device).unsqueeze(-1))  # (n_all, SEQ_LEN, 1)
            tgt_list.append(torch.tensor(tgt, device=self.device))                # (n_all, H)
            if use_fcov:
                # Each sampled window has its own target span, so its calendar
                # differs; a single shared block would be wrong for all but one.
                tdates = window_dates[start + SEQ_LEN:start + SEQ_LEN + H]
                fc = self.future_cov_.rows_for(np.asarray(tdates))
                fcov_list.append(
                    torch.tensor(fc, dtype=torch.float32, device=self.device)
                    .unsqueeze(0).expand(n_all_nodes, -1, -1)
                )
            else:
                fcov_list.append(None)
        if use_fcov:
            logger.info(f'  Stage-T future covariates: {len(fcov_list)} windows')

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.treescan_lr, weight_decay=1e-4)
        self.net.train()
        for epoch in range(self.treescan_epochs):
            epoch_loss = 0.0
            for ctx, true_all, fcov in zip(ctx_list, tgt_list, fcov_list):
                opt.zero_grad()
                # Recomputed every step (not hoisted out of the loop): it depends
                # on level_emb's CURRENT weights, which opt.step() updates each
                # iteration — a stale cached tensor would detach it from the graph.
                external_s = self.net.level_emb(level_idx_t) if use_hier_film else None
                _fkw = {'future_cov': fcov} if fcov is not None else {}
                pred_n = self.net(ctx, apply_treescan=True, external_s=external_s,
                                  **_fkw)                       # (n_all, H), normalised
                pred_all = pred_n * scale_t                    # original scale

                loss = pred_all.new_zeros(())
                for idxs in level_idx_arrays:
                    if idxs.numel() == 0:
                        continue
                    idx = idxs.to(self.device)
                    d2 = denom_sq[idx].unsqueeze(1)
                    mse = (pred_all[idx] - true_all[idx]).pow(2)
                    loss = loss + (mse / d2).mean()
                loss = loss / max(len(level_idx_arrays), 1)

                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                opt.step()
                epoch_loss += loss.item()

            logger.info(
                f'  Stage T epoch {epoch + 1}/{self.treescan_epochs} '
                f'| loss={epoch_loss / len(ctx_list):.5f}'
            )

        logger.info('Stage T (TreeScan) fine-tuning complete.')
