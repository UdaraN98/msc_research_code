"""
Mamba Global Model for M5 Hierarchical Time-Series Forecasting.

Implements the Mamba (selective SSM) architecture in pure PyTorch without
any CUDA-specific kernels, making it compatible with Apple MPS.

The key difference from S4: the selection mechanism makes B, C, and Δ
*input-dependent*, so the model can selectively attend to or ignore inputs.
A is still a learnable diagonal parameter (not input-dependent).

Architecture per Mamba block:
  LayerNorm → {expand → depthwise conv1d → SiLU → selective_SSM} ⊗ gate → project → residual

The sequential scan is O(L·d_state) — acceptable for L = SEQ_LEN = 56.

Reference
---------
Gu & Dao "Mamba: Linear-Time Sequence Modeling with Selective State Spaces."
ICLR 2024.  https://arxiv.org/abs/2312.00752
"""

import math
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ssm_base import SSMGlobalBase

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Selective SSM (inner scan)
# ─────────────────────────────────────────────────────────────────────────────

class SelectiveSSM(nn.Module):
    """
    Mamba-style selective scan.

    Unlike S4, B, C, and Δ are all functions of the current input, enabling
    the model to decide *what* to remember or forget at each timestep.

    Recurrence (per timestep t):
        Δ_t  = softplus(W_dt_proj(W_dt(x_t)))         # (B, d_inner)
        B_t  = W_B(x_t)                               # (B, d_state)
        C_t  = W_C(x_t)                               # (B, d_state)
        dA_t = exp(Δ_t[..., None] * A[None, ...])     # (B, d_inner, d_state)
        dB_t = Δ_t[..., None] * B_t[:, None, :]       # (B, d_inner, d_state)
        h_t  = dA_t * h_{t-1} + dB_t * x_t[..., None]
        y_t  = (C_t[:, None, :] * h_t).sum(-1)        # (B, d_inner)
    """

    def __init__(self, d_inner: int, d_state: int, dt_rank: int):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state

        # A: diagonal real-negative, init so timescales span 1 … d_state
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.log_A = nn.Parameter(
            torch.log(A_init).unsqueeze(0).expand(d_inner, -1).clone()
        )

        # Input-dependent projections for Δ (two-stage: low-rank → full rank)
        self.W_dt      = nn.Linear(d_inner, dt_rank, bias=True)
        self.W_dt_proj = nn.Linear(dt_rank, d_inner, bias=False)

        # Input-dependent B and C
        self.W_B = nn.Linear(d_inner, d_state, bias=False)
        self.W_C = nn.Linear(d_inner, d_state, bias=False)

        # Initialise dt bias to match the paper's softplus-inverse of U(dt_min, dt_max)
        dt_init = torch.exp(
            torch.rand(dt_rank) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.W_dt.bias[:dt_rank].copy_(inv_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, L, d_inner) → y : (B, L, d_inner)"""
        B, L, _ = x.shape
        A = -torch.exp(self.log_A)  # (d_inner, d_state) — all negative

        # Compute input-dependent parameters for every timestep at once
        dt   = F.softplus(self.W_dt_proj(self.W_dt(x)))  # (B, L, d_inner)
        B_t  = self.W_B(x)                               # (B, L, d_state)
        C_t  = self.W_C(x)                               # (B, L, d_state)

        # Sequential scan (L = 56 — short enough that a Python loop is fast)
        h    = x.new_zeros(B, self.d_inner, self.d_state)
        ys   = []
        for t in range(L):
            dt_t = dt[:, t, :]                               # (B, d_inner)
            dA   = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))   # (B, d_inner, d_state)
            dB   = dt_t.unsqueeze(-1) * B_t[:, t, :].unsqueeze(1)   # (B, d_inner, d_state)
            h    = dA * h + dB * x[:, t, :].unsqueeze(-1)            # (B, d_inner, d_state)
            y_t  = (C_t[:, t, :].unsqueeze(1) * h).sum(-1)           # (B, d_inner)
            ys.append(y_t)

        return torch.stack(ys, dim=1)  # (B, L, d_inner)


# ─────────────────────────────────────────────────────────────────────────────
#  Mamba block
# ─────────────────────────────────────────────────────────────────────────────

class MambaBlock(nn.Module):
    """
    Full Mamba residual block.

      x → LayerNorm → expand to (x_in, z) → conv1d(x_in) → SiLU →
          SelectiveSSM → gate with SiLU(z) → project → add residual
    """

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        d_inner  = expand * d_model
        dt_rank  = max(1, d_model // 16)

        self.norm      = nn.LayerNorm(d_model)
        self.in_proj   = nn.Linear(d_model, 2 * d_inner, bias=False)  # x and z branch

        # Causal depthwise conv: captures local context before the SSM
        self.conv      = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=True,
        )

        self.ssm       = SelectiveSSM(d_inner, d_state, dt_rank)
        self.out_proj  = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x  = self.norm(x)

        xz = self.in_proj(x)                            # (B, L, 2·d_inner)
        x_in, z = xz.chunk(2, dim=-1)                  # each (B, L, d_inner)

        # Causal conv1d  (conv pads d_conv-1 on left; trim right to restore L)
        x_in = self.conv(x_in.permute(0, 2, 1))        # (B, d_inner, L + d_conv - 1)
        x_in = x_in[:, :, :residual.shape[1]]          # trim to (B, d_inner, L)
        x_in = F.silu(x_in.permute(0, 2, 1))           # (B, L, d_inner)

        y = self.ssm(x_in)                              # (B, L, d_inner)
        y = y * F.silu(z)                               # gating
        return self.out_proj(y) + residual


# ─────────────────────────────────────────────────────────────────────────────
#  Full network
# ─────────────────────────────────────────────────────────────────────────────

class MambaNet(nn.Module):
    """
    Stack of Mamba blocks for univariate multi-step forecasting.

    Input  : (B, SEQ_LEN, 1)
    Output : (B, horizon)
    """

    def __init__(self, d_model: int, d_state: int, d_conv: int,
                 expand: int, n_layers: int, horizon: int):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.blocks     = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)          # (B, L, d_model)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = x[:, -1, :]                 # last-step representation
        return self.head(x)             # (B, horizon)


# ─────────────────────────────────────────────────────────────────────────────
#  Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class MambaGlobalModel(SSMGlobalBase):
    """
    Mamba global forecasting model.

    Trains a single Mamba network across all 3,049 bottom-level series.
    The selective SSM gives the model adaptive memory: it learns *which*
    past observations are relevant for each step's prediction.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('mamba_global', {})
        self.d_model    = cfg.get('d_model',   64)
        self.d_state    = cfg.get('d_state',   16)
        self.d_conv     = cfg.get('d_conv',    4)
        self.expand     = cfg.get('expand',    2)
        self.n_layers   = cfg.get('n_layers',  4)
        self.epochs     = cfg.get('epochs',    30)
        self.batch_size = cfg.get('batch_size', 256)
        self.lr         = cfg.get('learning_rate', 1e-3)

    def _build_network(self) -> nn.Module:
        logger.info(
            f"Mamba: d_model={self.d_model}, d_state={self.d_state}, "
            f"d_conv={self.d_conv}, expand={self.expand}, n_layers={self.n_layers}"
        )
        return MambaNet(
            self.d_model, self.d_state, self.d_conv,
            self.expand, self.n_layers, self.horizon,
        )
