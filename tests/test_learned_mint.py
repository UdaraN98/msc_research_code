"""
Phase 1 (Experiment F1) — tests for the learned-weight MinTrace projection
head (m5_baselines/models/learned_mint.py).

Uses the same tiny synthetic hierarchy as test_composite_loss.py:
  Level0: A0 = B0+B1, A1 = B2+B3   (2 aggregates)
  Bottom: B0, B1, B2, B3           (4 items, rows 2-5 of S == identity)
"""

import numpy as np
import pytest
import scipy.sparse
import torch

from m5_baselines.models.learned_mint import LearnedMinTProjection, LearnedMinTLoss
from m5_baselines.models.reconciliation_losses import ProjectionOLSLoss


def _make_tiny_S() -> scipy.sparse.csr_matrix:
    S = np.array([
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    return scipy.sparse.csr_matrix(S)


def _S_tensor() -> torch.Tensor:
    return torch.tensor(_make_tiny_S().toarray().astype(np.float32))


LEVEL_IDX = [
    torch.tensor([0, 1], dtype=torch.long),        # level 0 — aggregates
    torch.tensor([2, 3, 4, 5], dtype=torch.long),   # level 1 — bottom (identity rows)
]
BOTTOM_ROW_IDX = torch.tensor([2, 3, 4, 5], dtype=torch.long)  # rows of S that are the bottom identity block


class TestCoherence:
    """y~ must always lie in col(S), for ANY w — the structural guarantee."""

    @pytest.mark.parametrize('tying', ['level', 'node'])
    @pytest.mark.parametrize('solver', ['cholesky', 'cg'])
    def test_coherence_holds_for_random_w(self, tying, solver):
        torch.manual_seed(0)
        S_t = _S_tensor()
        proj = LearnedMinTProjection(
            S_t, tying=tying, level_idx_arrays=LEVEL_IDX, solver=solver, cg_iters=50,
        )
        with torch.no_grad():
            proj.w.copy_(torch.randn_like(proj.w) * 2.0)  # random weights, not init

        pred_bottom = torch.randn(4, 3)  # (n_bottom, H)
        pred_all = S_t @ pred_bottom
        y_tilde = proj(pred_all)

        # Coherence check: recompute aggregates from y~'s own bottom rows and
        # compare against y~ itself. A_agg y~ = S @ y~[bottom_rows] - y~ = 0.
        recomputed = S_t @ y_tilde[BOTTOM_ROW_IDX]
        residual = (recomputed - y_tilde).abs().max().item()
        assert residual < 1e-4, f"coherence violated: residual={residual}"


class TestInitEquivalence:
    """softplus(w)=1 at init must recover ProjectionOLSLoss's fixed projection exactly."""

    @pytest.mark.parametrize('tying', ['level', 'node'])
    @pytest.mark.parametrize('solver', ['cholesky', 'cg'])
    def test_matches_projection_ols_at_init(self, tying, solver):
        S_t = _S_tensor()
        proj = LearnedMinTProjection(
            S_t, tying=tying, level_idx_arrays=LEVEL_IDX, solver=solver, cg_iters=50,
        )
        ols = ProjectionOLSLoss(S_t)

        torch.manual_seed(1)
        pred_bottom = torch.randn(4, 5)
        pred_all = S_t @ pred_bottom

        with torch.no_grad():
            y_tilde = proj(pred_all)
            y_ols = ols.P @ pred_all

        assert torch.allclose(y_tilde, y_ols, atol=1e-4)


class TestSolverAgreement:
    def test_cg_matches_cholesky_at_random_w(self):
        torch.manual_seed(2)
        S_t = _S_tensor()
        proj_chol = LearnedMinTProjection(
            S_t, tying='node', level_idx_arrays=LEVEL_IDX, solver='cholesky',
        )
        proj_cg = LearnedMinTProjection(
            S_t, tying='node', level_idx_arrays=LEVEL_IDX, solver='cg', cg_iters=100,
        )
        with torch.no_grad():
            w_rand = torch.randn(6) * 1.5
            proj_chol.w.copy_(w_rand)
            proj_cg.w.copy_(w_rand)

        pred_bottom = torch.randn(4, 4)
        pred_all = S_t @ pred_bottom
        with torch.no_grad():
            y_chol = proj_chol(pred_all)
            y_cg = proj_cg(pred_all)

        assert torch.allclose(y_chol, y_cg, atol=1e-4)


class TestGradientFlow:
    def test_gradient_reaches_w(self):
        torch.manual_seed(3)
        S_t = _S_tensor()
        denom_sq = torch.ones(6)
        loss_fn = LearnedMinTLoss(S_t, LEVEL_IDX, denom_sq, tying='level', solver='cg', cg_iters=20)

        pred_bottom = torch.randn(4, 3, requires_grad=True)
        true_bottom = torch.randn(4, 3)
        loss = loss_fn(pred_bottom, true_bottom)
        loss.backward()

        assert loss_fn.projection.w.grad is not None
        assert loss_fn.projection.w.grad.abs().sum().item() > 0
        assert pred_bottom.grad is not None
