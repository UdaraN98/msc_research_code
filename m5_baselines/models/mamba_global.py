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
O(L·d_state), simple and exact; kept as the numerical reference.
scan_mode='parallel' (default) computes the same recurrence for all timesteps
at once via `mps_selective_scan.selective_scan` (Hillis-Steele prefix scan),
using only slice/cat/mul/add so it runs on MPS.
scan_mode='chunked' bounds peak memory by scanning in chunks of `scan_chunk`
timesteps (`mps_selective_scan.selective_scan_chunked`), carrying state
between chunks.  Use `verify_scan_equivalence()` to check modes agree
numerically and compare wall-clock cost.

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
from torch.utils.checkpoint import checkpoint

from .ssm_base import SSMGlobalBase
from ..mps_selective_scan import selective_scan, selective_scan_chunked

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Scan equivalence check
# ─────────────────────────────────────────────────────────────────────────────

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
    net_chk = MambaNet(d_model, d_state, d_conv, expand, n_layers, horizon,
                        input_dim=1, scan_mode='chunked', scan_chunk=max(1, L // 3)).to(device)
    net_par.load_state_dict(net_seq.state_dict())
    net_chk.load_state_dict(net_seq.state_dict())
    net_seq.eval()
    net_par.eval()
    net_chk.eval()

    x = torch.randn(B, L, 1, device=device)
    with torch.no_grad():
        y_seq = net_seq(x)
        y_par = net_par(x)
        y_chk = net_chk(x)

    diff = (y_seq - y_par).abs().max().item()
    diff_chk = (y_seq - y_chk).abs().max().item()
    passed = diff < tol and diff_chk < tol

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
        'max_abs_diff_chunked': diff_chk,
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
        Δ_t  = softplus(W_dt_proj(W_dt(x_t)) [+ A_d·s])  # (B, d_inner)
        B_t  = W_B(x_t)                [+ W_sB·s]         # (B, d_state)
        C_t  = W_C(x_t)                [+ W_sC·s]         # (B, d_state)
        dA_t = exp(Δ_t[..., None] * A[None, ...])         # (B, d_inner, d_state)
        dB_t = Δ_t[..., None] * B_t[:, None, :]           # (B, d_inner, d_state)
        h_t  = dA_t * h_{t-1} + dB_t * x_t[..., None]
        y_t  = (C_t[:, None, :] * h_t).sum(-1)            # (B, d_inner)

    FiLM conditioning (conditioning.film_selectivity):
        s     : (B, s_dim) static series embedding vector
        A_d·s : injected into Δ BEFORE softplus (zero-init → identity at start)
        W_sB/W_sC: injected into B_t/C_t (zero-init → identity at start)
    """

    def __init__(self, d_inner: int, d_state: int, dt_rank: int,
                 scan_mode: str = 'parallel', s_dim: int = 0, scan_chunk: int = 256):
        super().__init__()
        self.d_inner    = d_inner
        self.d_state    = d_state
        self.scan_mode  = scan_mode
        self.scan_chunk = scan_chunk
        self.use_film   = s_dim > 0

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

        # FiLM static conditioning projections (zero-init → no effect at start)
        if self.use_film:
            self.W_s_dt = nn.Linear(s_dim, d_inner, bias=False)
            self.W_s_B  = nn.Linear(s_dim, d_state, bias=False)
            self.W_s_C  = nn.Linear(s_dim, d_state, bias=False)
            nn.init.zeros_(self.W_s_dt.weight)
            nn.init.zeros_(self.W_s_B.weight)
            nn.init.zeros_(self.W_s_C.weight)
        else:
            self.W_s_dt = self.W_s_B = self.W_s_C = None

        # Initialise dt bias to match the paper's softplus-inverse of U(dt_min, dt_max)
        dt_init = torch.exp(
            torch.rand(dt_rank) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.W_dt.bias[:dt_rank].copy_(inv_dt)

    def forward(self, x: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """
        x : (B, L, d_inner) → y : (B, L, d_inner)
        s : (B, s_dim) static conditioning vector, or None (no FiLM injection).

        When s is None the forward pass is numerically identical to the
        unconditioned version (no extra computation, all branches skipped).
        """
        B, L, _ = x.shape
        A = -torch.exp(self.log_A)  # (d_inner, d_state) — all negative

        # Pre-softplus Δ computation (split so FiLM can inject before activation)
        pre_dt = self.W_dt_proj(self.W_dt(x))  # (B, L, d_inner)
        B_t    = self.W_B(x)                   # (B, L, d_state)
        C_t    = self.W_C(x)                   # (B, L, d_state)

        # FiLM: inject static s as bias BEFORE softplus (zero-init → no-op at init)
        if s is not None and self.use_film:
            pre_dt = pre_dt + self.W_s_dt(s).unsqueeze(1)  # (B, 1, d_inner) broadcast
            B_t    = B_t    + self.W_s_B(s).unsqueeze(1)   # (B, 1, d_state)
            C_t    = C_t    + self.W_s_C(s).unsqueeze(1)   # (B, 1, d_state)

        dt = F.softplus(pre_dt)  # (B, L, d_inner)

        if self.scan_mode == 'parallel':
            return selective_scan(x, dt, A, B_t, C_t)
        if self.scan_mode == 'chunked':
            return selective_scan_chunked(x, dt, A, B_t, C_t, chunk_size=self.scan_chunk)

        # Sequential scan (L = 56 — short enough that a Python loop is fast)
        h  = x.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for t in range(L):
            dt_t = dt[:, t, :]                                          # (B, d_inner)
            dA   = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))      # (B, d_inner, d_state)
            dB   = dt_t.unsqueeze(-1) * B_t[:, t, :].unsqueeze(1)      # (B, d_inner, d_state)
            h    = dA * h + dB * x[:, t, :].unsqueeze(-1)              # (B, d_inner, d_state)
            y_t  = (C_t[:, t, :].unsqueeze(1) * h).sum(-1)             # (B, d_inner)
            ys.append(y_t)

        return torch.stack(ys, dim=1)  # (B, L, d_inner)


# ─────────────────────────────────────────────────────────────────────────────
#  Mamba block
# ─────────────────────────────────────────────────────────────────────────────

class MambaBlock(nn.Module):
    """
    Full Mamba residual block.

      x → LayerNorm → expand to (x_in, z) → conv1d(x_in) → SiLU →
          SelectiveSSM(s) → gate with SiLU(z) → project → add residual

    When s=None (default) the block is identical to the unconditioned version.
    s is the static series conditioning vector produced by MambaNet when
    conditioning.film_selectivity is enabled.
    """

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int,
                 scan_mode: str = 'parallel', s_dim: int = 0, scan_chunk: int = 256):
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

        self.ssm       = SelectiveSSM(d_inner, d_state, dt_rank,
                                      scan_mode=scan_mode, s_dim=s_dim, scan_chunk=scan_chunk)
        self.out_proj  = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        x  = self.norm(x)

        xz = self.in_proj(x)                            # (B, L, 2·d_inner)
        x_in, z = xz.chunk(2, dim=-1)                  # each (B, L, d_inner)

        # Causal conv1d  (conv pads d_conv-1 on left; trim right to restore L)
        x_in = self.conv(x_in.permute(0, 2, 1))        # (B, d_inner, L + d_conv - 1)
        x_in = x_in[:, :, :residual.shape[1]]          # trim to (B, d_inner, L)
        x_in = F.silu(x_in.permute(0, 2, 1))           # (B, L, d_inner)

        y = self.ssm(x_in, s=s)                         # (B, L, d_inner)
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

    Conditioning (all disabled by default; enabled via config flags):
      per_series_affine : per-item learned scale+bias on z after the head
      embedding_bias    : item/dept/cat embeddings added to input projection
      film_selectivity  : static s injected into Δ/B/C inside SelectiveSSM
    """

    def __init__(
        self,
        d_model:   int, d_state: int, d_conv: int,
        expand:    int, n_layers: int, horizon: int,
        input_dim: int = 1, scan_mode: str = 'parallel', scan_chunk: int = 256,
        # ── Conditioning kwargs (all False/0 by default) ──────────────────────
        per_series_affine: bool = False, n_series: int = 0,
        embedding_bias:    bool = False,
        film_selectivity:  bool = False,
        n_items: int = 0, n_depts: int = 0, n_cats: int = 0, emb_dim: int = 16,
        n_stores: int = 1, n_states: int = 1,
        item_idx_map:  torch.Tensor | None = None,
        dept_idx_map:  torch.Tensor | None = None,
        cat_idx_map:   torch.Tensor | None = None,
        store_idx_map: torch.Tensor | None = None,
        state_idx_map: torch.Tensor | None = None,
        # ── TreeScan kwargs (Exp F2; disabled unless parent_idx is given) ──────
        treescan_parent_idx:    torch.Tensor | None = None,
        treescan_child_offsets: torch.Tensor | None = None,
        treescan_child_indices: torch.Tensor | None = None,
        treescan_every_k_layers: int = 1,
        treescan_rounds: int = 1,
        # ── Hierarchy-level FiLM (Exp F3; disabled unless n_levels > 0) ────────
        hier_film: bool = False, n_levels: int = 0,
        # ── Known-future covariates (disabled unless future_cov_dim > 0) ──────
        future_cov_dim: int = 0,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)

        # s_dim: dimension of the static conditioning vector fed to each block.
        # hier_film (Exp F3) can enable this on its own, independent of
        # film_selectivity/embedding_bias — see forward()'s use_film below and
        # mamba_treescan.py: hier_film's s comes only from external_s during
        # Stage T, never from series_idx, so it doesn't need (and must NOT
        # require) conditioning_enabled's bottom-level SeriesEmbedding path.
        s_dim = emb_dim if (embedding_bias or film_selectivity or hier_film) else 0

        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand,
                       scan_mode=scan_mode, s_dim=s_dim, scan_chunk=scan_chunk)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon)

        # Known-future covariates: an additive, per-horizon-step correction on
        # top of the base head.  The context vector is broadcast across the
        # horizon and concatenated with that step's calendar row, so the
        # correction can interact with the series' own state rather than being
        # a fixed global weekday offset.  Zero-initialised, so a network built
        # with future_cov_dim > 0 is bit-identical to one without until it
        # trains — the same identity-at-init discipline as TreeScan/FiLM.
        self.future_cov_dim = future_cov_dim
        if future_cov_dim > 0:
            self.future_head = nn.Linear(d_model + future_cov_dim, 1)
            nn.init.zeros_(self.future_head.weight)
            nn.init.zeros_(self.future_head.bias)
        else:
            self.future_head = None

        # ── Per-series affine ─────────────────────────────────────────────────
        if per_series_affine and n_series > 0:
            from .conditioning import PerSeriesAffine
            self.affine = PerSeriesAffine(n_series, horizon)
        else:
            self.affine = None

        # ── Shared series embedding (for EmbeddingBias and/or FiLM) ───────────
        self.use_embedding_bias = embedding_bias
        # hier_film also gates s into the blocks (via external_s), independent
        # of film_selectivity — see s_dim above.
        self.use_film           = film_selectivity or hier_film
        if (embedding_bias or film_selectivity) and n_items > 0:
            from .conditioning import SeriesEmbedding
            self.series_emb = SeriesEmbedding(
                n_items, n_depts, n_cats, emb_dim, n_stores=n_stores, n_states=n_states,
            )
            # Register lookup buffers; moved to device when net.to(device) is called
            self.register_buffer('item_idx_map', item_idx_map)
            self.register_buffer('dept_idx_map', dept_idx_map)
            self.register_buffer('cat_idx_map',  cat_idx_map)
            self.register_buffer('store_idx_map', store_idx_map)
            self.register_buffer('state_idx_map', state_idx_map)
        else:
            self.series_emb    = None
            self.item_idx_map  = None
            self.dept_idx_map  = None
            self.cat_idx_map   = None
            self.store_idx_map = None
            self.state_idx_map = None

        # EmbeddingBias: project s → d_model, zero-init so start = identity
        if embedding_bias and n_items > 0:
            self.emb_bias_proj = nn.Linear(emb_dim, d_model, bias=False)
            nn.init.zeros_(self.emb_bias_proj.weight)
        else:
            self.emb_bias_proj = None

        # ── TreeScan: single shared block reused at every insertion point ──────
        # (fewer params than one instance per layer — same ERM-lesson regularization
        # preference as LearnedMinTHead's default level-tying). Identity-at-init;
        # only invoked when forward(..., apply_treescan=True) — see forward().
        if treescan_parent_idx is not None:
            from .treescan import TreeScanBlock
            self.treescan = TreeScanBlock(
                d_model, treescan_parent_idx, treescan_child_offsets, treescan_child_indices,
            )
            self.treescan_every_k_layers = treescan_every_k_layers
            self.treescan_rounds = treescan_rounds
        else:
            self.treescan = None

        # ── Hierarchy-level FiLM (Exp F3) ───────────────────────────────────────
        # Meaningful only when combined with TreeScan's tree-mode forward pass
        # (apply_treescan=True, one row per hierarchy node) — see forward()'s
        # external_s and mamba_treescan.py's Stage T. Requires film_selectivity
        # (or embedding_bias) for s_dim > 0 to actually be wired into the blocks.
        if hier_film and n_levels > 0:
            from .conditioning import LevelEmbedding
            self.level_emb = LevelEmbedding(n_levels, emb_dim)
        else:
            self.level_emb = None

    def _compute_s(self, series_idx: torch.Tensor | None) -> torch.Tensor | None:
        """Compute the static conditioning vector s from series embeddings."""
        if self.series_emb is None or series_idx is None:
            return None
        ii = self.item_idx_map[series_idx]
        di = self.dept_idx_map[series_idx]
        ci = self.cat_idx_map[series_idx]
        si = self.store_idx_map[series_idx]
        ti = self.state_idx_map[series_idx]
        return self.series_emb(ii, di, ci, si, ti)  # (B, emb_dim)

    def forward(
        self, x: torch.Tensor, series_idx: torch.Tensor | None = None,
        apply_treescan: bool = False, external_s: torch.Tensor | None = None,
        future_cov: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x              : (B, L, input_dim)
        series_idx     : (B,) LongTensor, or None when conditioning is disabled.
        apply_treescan : when True, B must equal n_all (every hierarchy node,
                         in S-matrix row order, from a single time window) —
                         TreeScanBlock is invoked between blocks. Default
                         False, standard per-series inference is unaffected
                         even when a treescan-capable network is used.
        external_s     : (B, emb_dim) precomputed static conditioning vector,
                         used INSTEAD OF series_idx-derived s when given (e.g.
                         Stage T's per-hierarchy-level embedding — series_idx
                         is bottom-series-scoped and not meaningful for a
                         tree-mode batch spanning every node). Default None.

        When series_idx is None, external_s is None, and apply_treescan is
        False (the defaults), the forward pass is bit-identical to the
        unconditioned, untreescanned model — every extra branch below is
        skipped entirely.
        """
        x = self.input_proj(x)          # (B, L, d_model)

        s = external_s if external_s is not None else self._compute_s(series_idx)

        # EmbeddingBias: add static s to every timestep of the input projection
        if self.use_embedding_bias and s is not None:
            x = x + self.emb_bias_proj(s).unsqueeze(1)  # broadcast over L

        use_treescan = apply_treescan and self.treescan is not None
        for li, block in enumerate(self.blocks):
            if apply_treescan and x.requires_grad:
                # Tree-mode batches are B=n_all (~9180 for CA_1) instead of the
                # usual mini-batch size, so retaining every block's L-step
                # recurrent activations for backward (the default) OOMs on
                # MPS — see README Phase 2. Gradient checkpointing recomputes
                # each block's forward during backward instead of storing it:
                # same output, ~n_layers-times less peak activation memory.
                # Gated on apply_treescan only, so Stage 1/2 and inference
                # (which never set it) are completely unaffected.
                x = checkpoint(block, x, s if self.use_film else None, use_reentrant=False)
            else:
                x = block(x, s=s if self.use_film else None)
            if use_treescan and (li + 1) % self.treescan_every_k_layers == 0:
                for _ in range(self.treescan_rounds):
                    x = self.treescan(x)

        x = self.norm(x)
        x = x[:, -1, :]                 # last-step representation
        z = self.head(x)                # (B, horizon)

        # Known-future covariates: (B, horizon, future_cov_dim) calendar rows
        # for the forecast days.  Skipped entirely when absent, so the default
        # path is unchanged.
        if self.future_head is not None and future_cov is not None:
            H = z.shape[1]
            ctx = x.unsqueeze(1).expand(-1, H, -1)           # (B, H, d_model)
            z = z + self.future_head(
                torch.cat([ctx, future_cov], dim=-1)
            ).squeeze(-1)                                     # (B, H)

        # Per-series affine: conditioned scale+bias on z
        if self.affine is not None and series_idx is not None:
            z = self.affine(z, series_idx)

        return z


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
        self.scan_chunk = cfg.get('scan_chunk', 256)

        # Set by MambaTreeScanModel.fit() before _build_network() is called
        # (Exp F2); None here so vanilla MambaGlobalModel is unaffected.
        self.treescan_tree = None            # (parent_idx, child_offsets, child_indices) or None
        self.treescan_every_k_layers = 1
        self.treescan_rounds = 1

        # n_hierarchy_levels is set by MambaTreeScanModel.fit() before
        # _build_network() is called, once hierarchy_levels is available
        # (Exp F3); 0 here so vanilla MambaGlobalModel is unaffected even
        # if conditioning.hier_film=true (n_levels=0 -> LevelEmbedding skipped).
        self.n_hierarchy_levels = 0

    def _build_network(self) -> nn.Module:
        logger.info(
            f"Mamba: d_model={self.d_model}, d_state={self.d_state}, "
            f"d_conv={self.d_conv}, expand={self.expand}, n_layers={self.n_layers}, "
            f"input_dim={self.input_dim}, scan_mode={self.scan_mode}"
        )
        cond_kwargs: dict = {}
        if self.conditioning_enabled:
            from .conditioning import build_lookup_tensors
            n_series = len(self.series_id_to_idx)
            item_t, dept_t, cat_t, store_t, state_t = build_lookup_tensors(
                self.series_to_cat_idxs, n_series
            )
            cond_kwargs = dict(
                per_series_affine=self.cond_per_series,
                n_series=n_series,
                embedding_bias=self.cond_embedding,
                film_selectivity=self.cond_film,
                n_items=len(self.item_to_idx),
                n_depts=len(self.dept_to_idx),
                n_cats=len(self.cat_to_idx),
                n_stores=max(len(self.store_to_idx), 1),
                n_states=max(len(self.state_to_idx), 1),
                emb_dim=self.cond_emb_dim,
                item_idx_map=item_t,
                dept_idx_map=dept_t,
                cat_idx_map=cat_t,
                store_idx_map=store_t,
                state_idx_map=state_t,
            )
            logger.info(
                f"  Conditioning: per_series={self.cond_per_series}, "
                f"embedding={self.cond_embedding}, film={self.cond_film}, "
                f"n_series={n_series}, emb_dim={self.cond_emb_dim}"
            )
        treescan_kwargs: dict = {}
        if self.treescan_tree is not None:
            parent_idx, child_offsets, child_indices = self.treescan_tree
            treescan_kwargs = dict(
                treescan_parent_idx=parent_idx,
                treescan_child_offsets=child_offsets,
                treescan_child_indices=child_indices,
                treescan_every_k_layers=self.treescan_every_k_layers,
                treescan_rounds=self.treescan_rounds,
            )
            logger.info(
                f"  TreeScan: enabled, every_k_layers={self.treescan_every_k_layers}, "
                f"rounds={self.treescan_rounds}, n_nodes={parent_idx.shape[0]}"
            )
        hier_film_kwargs: dict = {}
        if self.cond_hier_film and self.n_hierarchy_levels > 0:
            hier_film_kwargs = dict(hier_film=True, n_levels=self.n_hierarchy_levels)
            if 'emb_dim' not in cond_kwargs:
                hier_film_kwargs['emb_dim'] = self.cond_emb_dim
            logger.info(f"  Hierarchy FiLM: enabled, n_levels={self.n_hierarchy_levels}")

        fcov_kwargs: dict = {}
        if self.future_cov_enabled:
            # From the instance (default FUTURE_COV_DIM, set in SSMGlobalBase)
            # so a covariate builder with a different width can plug in.
            fcov_kwargs = dict(future_cov_dim=self.future_cov_dim)
            logger.info(f"  Future covariates: enabled, dim={self.future_cov_dim}")

        return MambaNet(
            self.d_model, self.d_state, self.d_conv,
            self.expand, self.n_layers, self.horizon,
            input_dim=self.input_dim, scan_mode=self.scan_mode, scan_chunk=self.scan_chunk,
            **cond_kwargs, **treescan_kwargs, **hier_film_kwargs, **fcov_kwargs,
        )
