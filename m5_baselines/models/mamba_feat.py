"""
Mamba (selective SSM) with feature-augmented input (Priority 1 — confound fix).

Identical architecture to MambaGlobalModel but:
  - reads hyperparameters from config['models']['mamba_feat']
  - sets input_mode='features', so the network receives (B, L, 1+n_feat).

Feature set: SSM_SAFE_FEATURE_COLS (22 columns — price, calendar, and SNAP
features that are known at forecast time and do not leak target-derived
information). This isolates the effect of the feature-augmented input from
the reconciliation losses studied by MambaDiffReconModel and its subclasses.
"""

from .mamba_global import MambaGlobalModel
from .ssm_base import SSM_SAFE_FEATURE_COLS


class MambaFeatModel(MambaGlobalModel):
    """Mamba trained with demand-history and price features (22-dim input)."""

    def __init__(self, config: dict):
        cfg_base = config.get('models', {}).get('mamba_global', {})
        cfg_feat = config.get('models', {}).get('mamba_feat', {})
        cfg = dict(cfg_base, **cfg_feat)
        super().__init__({'models': {'mamba_global': cfg}})
        self.input_mode = 'features'
        self.feature_cols = list(SSM_SAFE_FEATURE_COLS)
