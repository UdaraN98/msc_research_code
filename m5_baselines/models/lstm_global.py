"""
Global LSTM forecaster (stride-study control family).

A deliberately plain recurrent baseline trained with exactly the same windows,
scaling, loss and training loop as the SSM models (SSMGlobalBase), so a stride
effect seen here cannot be attributed to the SSM parameterisation.

Network
-------
  LSTM(input_dim → d_model, n_layers) over the SEQ_LEN context
  → last-step hidden state → Linear(d_model → horizon)
  [+ optional zero-init known-future covariate head, as in MambaNet]

Hyperparameters are read from config['models']['lstm_global'].
"""

import logging

import torch
import torch.nn as nn

from .ssm_base import SSMGlobalBase

logger = logging.getLogger(__name__)


class LSTMNet(nn.Module):
    """
    Input  : (B, SEQ_LEN, input_dim)
    Output : (B, horizon)
    """

    def __init__(self, input_dim: int, d_model: int, n_layers: int, horizon: int,
                 future_cov_dim: int = 0, n_series: int = 0, emb_dim: int = 16):
        super().__init__()
        # Optional series identity, as in DeepAR: a learned vector per series
        # concatenated to the input at every step.  Off (n_series = 0) by default.
        self.emb = nn.Embedding(n_series, emb_dim) if n_series else None
        extra = emb_dim if n_series else 0
        # No dropout: the training loop's val pass assumes no stochastic layers.
        self.lstm = nn.LSTM(input_dim + extra, d_model, num_layers=n_layers, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

        # Same design as MambaNet.future_head: context vector broadcast over the
        # horizon, concatenated with each step's calendar row, one additive
        # correction per step.  Zero-init, so identity at init.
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
        if self.emb is not None:
            e = (self.emb(series_idx) if series_idx is not None
                 else x.new_zeros(x.shape[0], self.emb.embedding_dim))
            x = torch.cat([x, e.unsqueeze(1).expand(-1, x.shape[1], -1)], dim=-1)
        out, _ = self.lstm(x)            # (B, L, d_model)
        h = self.norm(out[:, -1, :])     # last-step representation
        z = self.head(h)                 # (B, horizon)
        if self.future_head is not None and future_cov is not None:
            H = z.shape[1]
            ctx = h.unsqueeze(1).expand(-1, H, -1)
            z = z + self.future_head(torch.cat([ctx, future_cov], dim=-1)).squeeze(-1)
        return z


class LSTMGlobalModel(SSMGlobalBase):
    """One LSTM trained across all bottom-level series (direct multi-step)."""

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('lstm_global', {})
        self.d_model    = int(cfg.get('d_model', 64))
        self.n_layers   = int(cfg.get('n_layers', 2))
        self.epochs     = int(cfg.get('epochs', 10))
        self.batch_size = int(cfg.get('batch_size', 256))
        self.lr         = float(cfg.get('learning_rate', 1e-3))

    def _build_network(self) -> nn.Module:
        fc_dim = self.future_cov_dim if self.future_cov_enabled else 0
        logger.info(f"LSTM: d_model={self.d_model}, n_layers={self.n_layers}, "
                    f"input_dim={self.input_dim}, future_cov_dim={fc_dim}")
        n_series = len(self.series_id_to_idx) if self.cond_series_emb else 0
        return LSTMNet(self.input_dim, self.d_model, self.n_layers, self.horizon,
                       future_cov_dim=fc_dim, n_series=n_series,
                       emb_dim=self.cond_emb_dim)
