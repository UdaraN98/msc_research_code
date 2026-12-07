"""
S4D-Real Global Model for M5 Hierarchical Time-Series Forecasting.

Implements the Diagonal State Space (S4D) variant using only real arithmetic.
The sequence output is computed as a causal FFT convolution with a kernel
derived analytically from the discretised SSM parameters — O(L log L) per
channel, far cheaper than the O(L·N) sequential scan.

Architecture per block:
  LayerNorm → S4D kernel (FFT conv) → GELU → Linear → residual add

The full network:
  Linear(1 → d_model) → [n_layers × S4DBlock] → LayerNorm → last-step → Linear(→ horizon)
  [+ optional zero-init known-future covariate head, as in MambaNet]

References
----------
Gu et al. "On the Parameterization and Initialization of Diagonal State Space
Models." NeurIPS 2022.  https://arxiv.org/abs/2206.11893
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
#  Core S4D-Real layer
# ─────────────────────────────────────────────────────────────────────────────

class S4DKernel(nn.Module):
    """
    Single S4D-Real layer: diagonal real-valued SSM computed via convolution.

    State-space equations (continuous time):
        h'(t) = A h(t) + B u(t)
        y(t)  = C h(t) + D u(t)

    A is diagonal real-negative: A = -exp(log_A)  →  each state decays.
    Discretised with Zero-Order Hold (ZOH):
        A_bar = exp(Δ · A)           ∈ (0, 1)
        B_bar = (A_bar − 1) / A · B  > 0

    The output sequence is the causal convolution y = K * u + D·u, where
        K_n = C ⊙ A_bar^n ⊙ B_bar  summed over the state dimension.

    Computed via FFT:  O(L log L) instead of O(L·N).
    """

    def __init__(self, d_model: int, d_state: int = 16,
                 dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # A = -exp(log_A).  Init: timescales spread across [dt_min, dt_max].
        self.log_A = nn.Parameter(torch.FloatTensor(d_model, d_state).uniform_(-1.0, 1.0))

        # B, C: input/output projections onto state space
        self.B = nn.Parameter(torch.randn(d_model, d_state) * d_state ** -0.5)
        self.C = nn.Parameter(torch.randn(d_model, d_state) * d_state ** -0.5)

        # D: skip / feed-through (initialised to 1 for identity-like baseline)
        self.D = nn.Parameter(torch.ones(d_model))

        # Δ (step size) per channel, log-uniform in [dt_min, dt_max]
        log_dt = torch.linspace(math.log(dt_min), math.log(dt_max), d_model)
        self.log_dt = nn.Parameter(log_dt)

    # ── kernel construction ────────────────────────────────────────────────────
    def _kernel(self, L: int) -> torch.Tensor:
        """
        Compute convolution kernel K of shape (d_model, L).

        K[:, n] = sum_s  C[:, s] · A_bar[:, s]^n · B_bar[:, s]
        """
        dt    = torch.exp(self.log_dt).unsqueeze(-1)     # (d, 1)
        A     = -torch.exp(self.log_A)                   # (d, N)  all negative
        dtA   = dt * A                                   # (d, N)
        A_bar = torch.exp(dtA)                           # (d, N)  ∈ (0, 1)
        B_bar = (A_bar - 1.0) / A * self.B              # (d, N)  > 0

        # A_bar^n for n = 0 … L-1:  (L, d, N)
        n     = torch.arange(L, dtype=A_bar.dtype, device=A_bar.device)
        A_pow = A_bar.unsqueeze(0) ** n.view(L, 1, 1)   # (L, d, N)

        # K[n, d] = sum_N  C[d,N] · A_pow[n,d,N] · B_bar[d,N]
        K = (self.C.unsqueeze(0) * A_pow * B_bar.unsqueeze(0)).sum(-1)  # (L, d)
        return K.T.contiguous()  # (d, L)

    # ── forward ───────────────────────────────────────────────────────────────
    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        u : (B, L, d_model)
        y : (B, L, d_model)
        """
        B, L, d = u.shape
        K = self._kernel(L)   # (d, L)

        # Use next-power-of-2 FFT length for MPS buffer-alignment and speed
        fft_len = 1 << math.ceil(math.log2(2 * L + 1))              # e.g. L=56 → 128
        K_f = torch.fft.rfft(K, n=fft_len, dim=-1)                  # (d, fft_len//2+1)
        u_f = torch.fft.rfft(u.permute(0, 2, 1), n=fft_len, dim=-1) # (B, d, fft_len//2+1)
        y_f = K_f.unsqueeze(0) * u_f                                 # (B, d, fft_len//2+1)
        y   = torch.fft.irfft(y_f, n=fft_len, dim=-1)[:, :, :L]     # (B, d, L)
        y   = y.permute(0, 2, 1)                                      # (B, L, d)

        return y + self.D.unsqueeze(0).unsqueeze(0) * u              # skip conn


# ─────────────────────────────────────────────────────────────────────────────
#  Block and full network
# ─────────────────────────────────────────────────────────────────────────────

class S4DBlock(nn.Module):
    """Pre-norm S4D residual block: LayerNorm → S4D → GELU → Linear → add."""

    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        self.norm    = nn.LayerNorm(d_model)
        self.ssm     = S4DKernel(d_model, d_state)
        self.act     = nn.GELU()
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.ssm(x)
        x = self.act(x)
        x = self.out_proj(x)
        return x + residual


class S4DNet(nn.Module):
    """
    Stack of S4D blocks for univariate multi-step forecasting.

    Input  : (B, SEQ_LEN, 1)
    Output : (B, horizon)
    """

    def __init__(self, d_model: int, d_state: int, n_layers: int, horizon: int,
                 future_cov_dim: int = 0):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.blocks     = nn.ModuleList(
            [S4DBlock(d_model, d_state) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

        # Known-future covariates: same additive per-horizon-step head as
        # MambaNet (see mamba_global.py).  Built LAST and only when enabled, so
        # with future_cov_dim=0 the parameter set and RNG consumption — hence
        # every initial weight and output — are exactly the original S4DNet's;
        # with it enabled the zero-init head leaves outputs unchanged at init.
        self.future_cov_dim = future_cov_dim
        if future_cov_dim > 0:
            self.future_head = nn.Linear(d_model + future_cov_dim, 1)
            nn.init.zeros_(self.future_head.weight)
            nn.init.zeros_(self.future_head.bias)
        else:
            self.future_head = None

    def forward(self, x: torch.Tensor,
                future_cov: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, L, 1); future_cov: (B, horizon, future_cov_dim) or None."""
        x = self.input_proj(x)       # (B, L, d)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = x[:, -1, :]              # last timestep representation
        z = self.head(x)             # (B, horizon)
        if self.future_head is not None and future_cov is not None:
            H = z.shape[1]
            ctx = x.unsqueeze(1).expand(-1, H, -1)           # (B, H, d_model)
            z = z + self.future_head(
                torch.cat([ctx, future_cov], dim=-1)
            ).squeeze(-1)                                     # (B, H)
        return z


# ─────────────────────────────────────────────────────────────────────────────
#  Wrapper (inherits training loop from SSMGlobalBase)
# ─────────────────────────────────────────────────────────────────────────────

class S4GlobalModel(SSMGlobalBase):
    """
    S4D-Real global forecasting model.

    Trains a single S4D network across all bottom-level series.  Convolution
    kernels are computed from learnable SSM parameters at each forward pass,
    giving O(L log L) sequence processing — efficient even for long contexts.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('s4_global', {})
        self.d_model  = cfg.get('d_model',  64)
        self.d_state  = cfg.get('d_state',  16)
        self.n_layers = cfg.get('n_layers', 4)
        self.epochs   = cfg.get('epochs',   30)
        self.batch_size = cfg.get('batch_size', 256)
        self.lr       = cfg.get('learning_rate', 1e-3)

    def _build_network(self) -> nn.Module:
        logger.info(
            f"S4D-Real: d_model={self.d_model}, d_state={self.d_state}, "
            f"n_layers={self.n_layers}"
        )
        fc_dim = self.future_cov_dim if self.future_cov_enabled else 0
        if fc_dim:
            logger.info(f"  Future covariates: enabled, dim={fc_dim}")
        return S4DNet(self.d_model, self.d_state, self.n_layers, self.horizon,
                      future_cov_dim=fc_dim)
