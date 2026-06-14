"""
Mamba Global Model for M5 Hierarchical Time-Series Forecasting.

Implements the Mamba (selective SSM) architecture in pure PyTorch without
any CUDA-specific kernels, making it compatible with Apple MPS.

The key difference from S4: the selection mechanism makes B, C, and Δ
*input-dependent*, so the model can selectively attend to or ignore inputs.
A is still a learnable diagonal parameter (not input-dependent).

Architecture per Mamba block:
  LayerNorm → {expand → depthwise conv1d → SiLU → selective_SSM} ⊗ gate → project → residual

Scan modes
----------
scan_mode='sequential' steps through L=SEQ_LEN timesteps with a Python loop —
O(L·d_state), simple and exact.
scan_mode='parallel' (default) computes the same recurrence for all timesteps
at once via `_parallel_scan` (sequential-doubling prefix scan), using only
slice/cat/mul/add so it runs on MPS.  Use `verify_scan_equivalence()` to check
the two modes agree numerically and compare wall-clock cost.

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
#  Parallel scan
# ─────────────────────────────────────────────────────────────────────────────

def _parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute the linear recurrence h[t] = a[t]*h[t-1] + b[t], h[-1]=0,
    for all t simultaneously using sequential doubling.

    Inputs
    ------
    a, b : (B, L, D, N) — scan is over dim 1 (L).

    Returns
    -------
    h : (B, L, D, N)   where h[t] = prefix-product of a's applied to b's.

    Algorithm
    ---------
    Sequential doubling (work-efficient parallel prefix scan):
      Round k uses step size 2^(k-1).  For each t >= step:
        new_b[t] = a[t] * b[t-step] + b[t]   (using current a, b)
        new_a[t] = a[t] * a[t-step]
      Positions 0..step-1 are left unchanged (a_prev=1, b_prev=0 implicitly).
    After ceil(log2 L) rounds, b[t] = h[t].

    MPS compatibility: uses only slice, cat, mul, add — no custom CUDA ops.
    """
    L = a.shape[1]
    a_s, b_s = a, b
    step = 1
    while step < L:
        n_shift = L - step
        a_prev_body = a_s[:, :n_shift]
        b_prev_body = b_s[:, :n_shift]
        new_b_tail = a_s[:, step:] * b_prev_body + b_s[:, step:]
        new_a_tail = a_s[:, step:] * a_prev_body
        b_s = torch.cat([b_s[:, :step], new_b_tail], dim=1)
        a_s = torch.cat([a_s[:, :step], new_a_tail], dim=1)
        step *= 2
    return b_s


def verify_scan_equivalence(
    d_model: int = 64, d_state: int = 16, d_conv: int = 4, expand: int = 2,
    n_layers: int = 1, horizon: int = 28, L: int = 56, B: int = 8,
    tol: float = 1e-4, device: str = 'cpu',
) -> dict:
    """
    Assert numerical equivalence between sequential and parallel Mamba scans.

    Builds two networks with identical weights (one per scan_mode), runs a
    random batch, and checks that outputs agree within *tol*.  Also reports
    a wall-clock timing comparison (20 forward passes each).

    Returns a result dict:
      passed, max_abs_diff, tolerance, t_seq_ms, t_par_ms, speedup_fwd, device
    """
    import time

    net_seq = MambaNet(d_model, d_state, d_conv, expand, n_layers, horizon,
                        input_dim=1, scan_mode='sequential').to(device)
    net_par = MambaNet(d_model, d_state, d_conv, expand, n_layers, horizon,
                        input_dim=1, scan_mode='parallel').to(device)
    net_par.load_state_dict(net_seq.state_dict())
    net_seq.eval()
    net_par.eval()

    x = torch.randn(B, L, 1, device=device)
    with torch.no_grad():
        y_seq = net_seq(x)
        y_par = net_par(x)

    diff = (y_seq - y_par).abs().max().item()
    passed = diff < tol

    n_w, n_r = 5, 20
    with torch.no_grad():
        for _ in range(n_w):
            x_t = net_seq(x)
        t0 = time.perf_counter()
        for _ in range(n_r):
            x_t = net_seq(x)
        t_seq = (time.perf_counter() - t0) / n_r

        for _ in range(n_w):
            x_t = net_par(x)
        t0 = time.perf_counter()
        for _ in range(n_r):
            x_t = net_par(x)
        t_par = (time.perf_counter() - t0) / n_r

    return {
        'passed': passed,
        'max_abs_diff': diff,
        'tolerance': tol,
        't_seq_ms': round(t_seq * 1000.0, 3),
        't_par_ms': round(t_par * 1000.0, 3),
        'speedup_fwd': round(t_seq / max(t_par, 1e-9), 2),
        'device': device,
    }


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

    def __init__(self, d_inner: int, d_state: int, dt_rank: int, scan_mode: str = 'parallel'):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.scan_mode = scan_mode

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

        if self.scan_mode == 'parallel':
            # All-timesteps-at-once recurrence coefficients, then a
            # work-efficient prefix scan (no Python loop over L).
            dA_all  = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B,L,d_inner,d_state)
            dBx_all = dt.unsqueeze(-1) * B_t.unsqueeze(2) * x.unsqueeze(-1)      # (B,L,d_inner,d_state)
            h_all   = _parallel_scan(dA_all, dBx_all)                            # (B,L,d_inner,d_state)
            y = (C_t.unsqueeze(2) * h_all).sum(-1)                               # (B,L,d_inner)
            return y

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

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int,
                 scan_mode: str = 'parallel'):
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

        self.ssm       = SelectiveSSM(d_inner, d_state, dt_rank, scan_mode=scan_mode)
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

    Input  : (B, SEQ_LEN, input_dim)   input_dim=1 for raw sales; >1 for features
    Output : (B, horizon)
    """

    def __init__(self, d_model: int, d_state: int, d_conv: int,
                 expand: int, n_layers: int, horizon: int,
                 input_dim: int = 1, scan_mode: str = 'parallel'):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks     = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, scan_mode=scan_mode) for _ in range(n_layers)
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
        self.scan_mode  = cfg.get('scan_mode', 'parallel')

    def _build_network(self) -> nn.Module:
        logger.info(
            f"Mamba: d_model={self.d_model}, d_state={self.d_state}, "
            f"d_conv={self.d_conv}, expand={self.expand}, n_layers={self.n_layers}, "
            f"input_dim={self.input_dim}, scan_mode={self.scan_mode}"
        )
        return MambaNet(
            self.d_model, self.d_state, self.d_conv,
            self.expand, self.n_layers, self.horizon,
            input_dim=self.input_dim, scan_mode=self.scan_mode,
        )
