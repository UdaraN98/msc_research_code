"""
Global MLP forecaster (stride-study control family).

The simplest direct multi-step model: the flattened SEQ_LEN context goes
through a 2-hidden-layer MLP straight to the horizon.  It has no sequence
inductive bias at all, so it is the cleanest test of whether stride aliasing
is a property of direct multi-step training rather than of any recurrent or
state-space encoder.  Same windows, scaling, loss and loop as SSMGlobalBase.

Network
-------
  flatten(SEQ_LEN × input_dim) → Linear → GELU → Linear → GELU
  → Linear(d_model → horizon)
  [+ optional zero-init known-future covariate head, as in MambaNet]

Hyperparameters are read from config['models']['mlp_global'].
"""

import logging

import torch
import torch.nn as nn

from .ssm_base import SEQ_LEN, SSMGlobalBase

logger = logging.getLogger(__name__)


class MLPNet(nn.Module):
    """
    Input  : (B, seq_len, input_dim)
    Output : (B, horizon)
    """

    def __init__(self, input_dim: int, d_model: int, horizon: int,
                 seq_len: int = SEQ_LEN, future_cov_dim: int = 0,
                 n_series: int = 0, emb_dim: int = 16):
        super().__init__()
        # Optional series identity (DeepAR-style): a learned vector per series,
        # concatenated to the flattened context.  Off (n_series = 0) by default.
        self.emb = nn.Embedding(n_series, emb_dim) if n_series else None
        extra = emb_dim if n_series else 0
        self.body = nn.Sequential(       # Flatten kept: saved weights use these indices
            nn.Flatten(),
            nn.Linear(seq_len * input_dim + extra, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.GELU(),
        )
        self.head = nn.Linear(d_model, horizon)

        # Same design as MambaNet.future_head (zero-init → identity at init).
        self.future_cov_dim = future_cov_dim
        if future_cov_dim > 0:
            self.future_head = nn.Linear(d_model + future_cov_dim, 1)
            nn.init.zeros_(self.future_head.weight)
            nn.init.zeros_(self.future_head.bias)
        else:
            self.future_head = None

    def forward(self, x: torch.Tensor,
                future_cov: torch.Tensor | None = None,
                series_idx: torch.Tensor | None = None) -> torch.Tensor:
        x = x.flatten(1)
        if self.emb is not None:
            e = (self.emb(series_idx) if series_idx is not None
                 else x.new_zeros(x.shape[0], self.emb.embedding_dim))
            x = torch.cat([x, e], dim=-1)
        h = self.body(x)                 # (B, d_model)
        z = self.head(h)                 # (B, horizon)
        if self.future_head is not None and future_cov is not None:
            H = z.shape[1]
            ctx = h.unsqueeze(1).expand(-1, H, -1)
            z = z + self.future_head(torch.cat([ctx, future_cov], dim=-1)).squeeze(-1)
        return z


class MLPGlobalModel(SSMGlobalBase):
    """One MLP trained across all bottom-level series (direct multi-step)."""

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('mlp_global', {})
        self.d_model    = int(cfg.get('d_model', 64))
        self.epochs     = int(cfg.get('epochs', 10))
        self.batch_size = int(cfg.get('batch_size', 256))
        self.lr         = float(cfg.get('learning_rate', 1e-3))

    def _build_network(self) -> nn.Module:
        fc_dim = self.future_cov_dim if self.future_cov_enabled else 0
        logger.info(f"MLP: d_model={self.d_model}, input_dim={self.input_dim}, "
                    f"future_cov_dim={fc_dim}")
        n_series = len(self.series_id_to_idx) if self.cond_series_emb else 0
        return MLPNet(self.input_dim, self.d_model, self.horizon,
                      future_cov_dim=fc_dim, n_series=n_series,
                      emb_dim=self.cond_emb_dim)
