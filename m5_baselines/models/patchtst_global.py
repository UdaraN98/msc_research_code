"""
Global PatchTST-style forecaster (stride-study transformer family).

A compact direct multi-step patch transformer in the spirit of PatchTST
(Nie et al., ICLR 2023), trained with exactly the same windows, scaling, loss
and loop as the other families (SSMGlobalBase), so a stride effect seen here
belongs to direct multi-step training, not to the SSM / recurrent encoders.

Network
-------
  context (B, SEQ_LEN, input_dim)
  → non-overlapping patches (default 8 steps, stride 8: 56 → 7 patches)
  → Linear patch embedding (patch_len·input_dim → d_model)
    + learned positional embedding (one vector per patch)
  → n_layers pre-norm TransformerEncoder layers (d_model 64, 4 heads, GELU)
  → LayerNorm → flatten the patches → Linear(n_patches·d_model → horizon)
  [+ optional zero-init known-future covariate head, as in MambaNet]

The covariate head sees the mean-pooled patch representation (d_model wide,
the same width as the other families' context vector) concatenated with each
forecast step's calendar row, and adds one correction per output step.  It is
zero-initialised and built last, so at init a covariate-on network is
identical (same weights, same output) to a covariate-off one.

No dropout: the training loop's val pass assumes no stochastic layers.

Hyperparameters are read from config['models']['patchtst_global'].
"""

import logging

import torch
import torch.nn as nn

from .ssm_base import SEQ_LEN, SSMGlobalBase

logger = logging.getLogger(__name__)


class PatchTSTNet(nn.Module):
    """
    Input  : (B, seq_len, input_dim)
    Output : (B, horizon)
    """

    def __init__(self, input_dim: int, horizon: int, seq_len: int = SEQ_LEN,
                 patch_len: int = 8, patch_stride: int = 8, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, d_ff: int = 128,
                 future_cov_dim: int = 0):
        super().__init__()
        if patch_len > seq_len or patch_len < 1 or patch_stride < 1:
            raise ValueError(f'bad patching: patch_len={patch_len}, '
                             f'patch_stride={patch_stride}, seq_len={seq_len}')
        self.seq_len, self.patch_len, self.patch_stride = seq_len, patch_len, patch_stride
        self.n_patches = (seq_len - patch_len) // patch_stride + 1
        # Patches are taken from the END of the context, so the most recent
        # step is always covered even when patch_len does not tile seq_len.
        self.skip = seq_len - (patch_len + (self.n_patches - 1) * patch_stride)

        self.patch_embed = nn.Linear(patch_len * input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_ff, dropout=0.0,
            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.n_patches * d_model, horizon)

        # Built LAST so the RNG draws of every layer above are the same with
        # and without covariates; zero-init → identity at init.
        self.future_cov_dim = future_cov_dim
        if future_cov_dim > 0:
            self.future_head = nn.Linear(d_model + future_cov_dim, 1)
            nn.init.zeros_(self.future_head.weight)
            nn.init.zeros_(self.future_head.bias)
        else:
            self.future_head = None

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) → (B, n_patches, patch_len·C), time-major within a patch."""
        x = x[:, self.skip:, :]
        p = x.unfold(1, self.patch_len, self.patch_stride)   # (B, N, C, patch_len)
        p = p.transpose(2, 3)                                 # (B, N, patch_len, C)
        return p.reshape(p.shape[0], p.shape[1], -1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Patch tokens after the encoder: (B, n_patches, d_model)."""
        tok = self.patch_embed(self.patchify(x)) + self.pos_embed
        return self.norm(self.encoder(tok))

    def forward(self, x: torch.Tensor,
                future_cov: torch.Tensor | None = None) -> torch.Tensor:
        tok = self.encode(x)                       # (B, N, d_model)
        z = self.head(tok.flatten(1))              # (B, horizon)
        if self.future_head is not None and future_cov is not None:
            H = z.shape[1]
            ctx = tok.mean(dim=1).unsqueeze(1).expand(-1, H, -1)   # (B, H, d_model)
            z = z + self.future_head(torch.cat([ctx, future_cov], dim=-1)).squeeze(-1)
        return z


class PatchTSTGlobalModel(SSMGlobalBase):
    """One patch transformer trained across all bottom-level series."""

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('patchtst_global', {})
        self.d_model      = int(cfg.get('d_model', 64))
        self.n_heads      = int(cfg.get('n_heads', 4))
        self.n_layers     = int(cfg.get('n_layers', 2))
        self.d_ff         = int(cfg.get('d_ff', 128))
        self.patch_len    = int(cfg.get('patch_len', 8))
        self.patch_stride = int(cfg.get('patch_stride', 8))
        self.epochs       = int(cfg.get('epochs', 10))
        self.batch_size   = int(cfg.get('batch_size', 256))
        self.lr           = float(cfg.get('learning_rate', 1e-3))

    def _build_network(self) -> nn.Module:
        fc_dim = self.future_cov_dim if self.future_cov_enabled else 0
        net = PatchTSTNet(self.input_dim, self.horizon, patch_len=self.patch_len,
                          patch_stride=self.patch_stride, d_model=self.d_model,
                          n_heads=self.n_heads, n_layers=self.n_layers,
                          d_ff=self.d_ff, future_cov_dim=fc_dim)
        logger.info(f'PatchTST: d_model={self.d_model}, n_heads={self.n_heads}, '
                    f'n_layers={self.n_layers}, patches={net.n_patches}x{self.patch_len} '
                    f'(stride {self.patch_stride}), input_dim={self.input_dim}, '
                    f'future_cov_dim={fc_dim}')
        return net
