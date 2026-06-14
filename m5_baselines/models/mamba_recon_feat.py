"""
Mamba with differentiable hierarchical reconciliation + feature-augmented
input (Priority 1 fix combined with Priority 2/3 reconciliation losses).

Identical two-stage procedure to MambaDiffReconModel but:
  - reads hyperparameters from config['models']['mamba_recon_feat'],
    layered on top of config['models']['mamba_recon']
  - sets input_mode='features', so the network receives (B, L, 1+n_feat)
    in both Stage 1 (pre-training) and Stage 2 (reconciliation fine-tuning)
  - defaults recon_method to 'wrmsse' (the strongest level-stats method,
    rather than the original diff_mint_log)

Feature set: SSM_SAFE_FEATURE_COLS (22 columns), giving input_dim = 23.
"""

import logging

import numpy as np
import pandas as pd
import torch

from .mamba_recon import MambaDiffReconModel, SEQ_LEN
from .ssm_base import SSM_SAFE_FEATURE_COLS

logger = logging.getLogger(__name__)


class MambaReconFeatModel(MambaDiffReconModel):
    """Mamba reconciliation model trained on 22 safe features (23-dim input)."""

    def __init__(self, config: dict):
        cfg_recon = config.get('models', {}).get('mamba_recon', {})
        cfg_recon_feat = config.get('models', {}).get('mamba_recon_feat', {})
        cfg = dict(cfg_recon, **cfg_recon_feat)
        cfg.setdefault('recon_method', 'wrmsse')

        super().__init__({'models': {
            'mamba_global': config.get('models', {}).get('mamba_global', {}),
            'mamba_recon': cfg,
        }})

        self.input_mode = 'features'
        self.feature_cols = list(SSM_SAFE_FEATURE_COLS)

    def _build_recon_context(self, train_df, bottom_ids) -> torch.Tensor:
        """
        Feature-augmented reconciliation context.

        Uses self.feat_history_ (set during Stage 1) filtered to train-period
        dates so Stage 2 has no access to validation or test features.

        Returns
        -------
        X_ctx : (n_bottom, SEQ_LEN, input_dim) where input_dim = 1 + n_feat = 23
        """
        if self.feat_history_ is None or self.input_mode != 'features':
            logger.warning('feat_history_ not available — using raw context for Stage 2.')
            return super()._build_recon_context(train_df, bottom_ids)

        n_bottom = len(bottom_ids)
        ctx_arr = np.zeros((n_bottom, SEQ_LEN, self.input_dim), dtype=np.float32)

        train_dates = set(pd.to_datetime(train_df['date']).unique())
        fh = self.feat_history_.copy()
        fh['date'] = pd.to_datetime(fh['date'])
        train_fh = fh[fh['date'].isin(train_dates)]

        for i, uid in enumerate(bottom_ids):
            scale = self.scales_.get(uid, 1.0)
            grp = train_fh[train_fh['id'] == uid].sort_values('date')
            if not grp.empty:
                feat_mat = self._build_feat_matrix(grp, scale)
                if len(feat_mat) < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - len(feat_mat), self.input_dim), dtype=np.float32)
                    feat_mat = np.concatenate([pad, feat_mat], axis=0)
                ctx_arr[i] = feat_mat[-SEQ_LEN:]

        return torch.tensor(ctx_arr).to(device=self.device)
