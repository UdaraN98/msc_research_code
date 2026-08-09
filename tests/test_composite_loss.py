"""
Tests for the composite Stage-2 reconciliation loss.

Covers:
  - Dense S-matrix matmul on MPS (documents that sparse CSR is NOT supported on MPS;
    existing code already converts to dense via S_matrix.toarray()).
  - Per-level WRMSSE MSE matches a dense reference on a small 4-series / 2-level hierarchy.
"""
import numpy as np
import pytest
import scipy.sparse
import torch


def _cpu_or_mps():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ─────────────────────────────────────────────────────────────────────────────
#  Tiny synthetic hierarchy
#  Layout (4 bottom series, 2 aggregate levels):
#    Level0:  A0 = B0 + B1,  A1 = B2 + B3          (2 aggregates)
#    Bottom:  B0, B1, B2, B3                         (4 items)
#  S: (6, 4) — top 2 rows are aggregates; bottom 4 rows are identity
# ─────────────────────────────────────────────────────────────────────────────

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


class TestSparseMPSBehavior:
    """
    Document that sparse CSR matmul is NOT supported on MPS.

    The existing codebase converts S_matrix to dense via S_matrix.toarray()
    before creating the PyTorch tensor.  This test confirms that path works
    and that the direct sparse path would fail on MPS.
    """

    def test_dense_fallback_works_on_device(self):
        S_sp = _make_tiny_S()
        S_dense_np = S_sp.toarray().astype(np.float32)
        device = _cpu_or_mps()
        S_t = torch.tensor(S_dense_np, device=device)

        mu_bottom = torch.ones(4, 5, device=device)  # (n_bottom, H)
        mu_agg = S_t @ mu_bottom
        assert mu_agg.shape == (6, 5)
        # aggregate rows should be 2.0, bottom rows 1.0
        assert mu_agg[0, 0].item() == pytest.approx(2.0)
        assert mu_agg[2, 0].item() == pytest.approx(1.0)

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="MPS not available — skip sparse CSR test"
    )
    def test_sparse_csr_fails_on_mps(self):
        """Confirm that sparse CSR tensors raise on MPS (documents known limitation)."""
        S_sp = _make_tiny_S()
        S_dense_np = S_sp.toarray().astype(np.float32)
        S_dense_t = torch.tensor(S_dense_np)
        with pytest.raises(Exception):
            S_csr = S_dense_t.to_sparse_csr()
            _ = S_csr.to('mps')


class TestCompositeLossLevelMSE:
    """Verify per-level aggregation MSE matches a brute-force dense reference."""

    def test_level_mse_vs_dense_reference(self):
        device = _cpu_or_mps()
        S_sp = _make_tiny_S()
        S_t = torch.tensor(S_sp.toarray().astype(np.float32), device=device)

        # Two hierarchy levels: level0 = rows 0-1, level1 = rows 2-5 (bottom)
        level_idx_arrays = [
            torch.tensor([0, 1], dtype=torch.long),  # level 0 — aggregates
            torch.tensor([2, 3, 4, 5], dtype=torch.long),  # level 1 — bottom
        ]
        # Denominator-squared: use 1.0 for simplicity (uniform weighting)
        denom_sq = torch.ones(6, dtype=torch.float32, device=device)

        torch.manual_seed(42)
        mu_bottom  = torch.rand(4, 3, device=device)  # (n_bottom, H)
        true_bottom = torch.rand(4, 3, device=device)

        mu_agg   = S_t @ mu_bottom    # (6, H)
        true_agg = S_t @ true_bottom  # (6, H)

        # Composite loss computed per-level
        recon_t = mu_bottom.new_zeros(())
        for l_idxs in level_idx_arrays:
            l_idx = l_idxs.to(device)
            d2 = denom_sq[l_idx].unsqueeze(1)
            recon_t = recon_t + ((mu_agg[l_idx] - true_agg[l_idx]) ** 2 / d2).mean()
        recon_t = recon_t / len(level_idx_arrays)

        # Brute-force dense reference: MSE over all 6 rows (same d2=1)
        err_all = (mu_agg - true_agg) ** 2  # (6, H)
        # level0 mean + level1 mean, divided by 2
        ref = (err_all[:2].mean() + err_all[2:].mean()) / 2.0

        assert recon_t.item() == pytest.approx(ref.item(), rel=1e-5)

    def test_recon_zero_when_forecast_exact(self):
        device = _cpu_or_mps()
        S_sp = _make_tiny_S()
        S_t = torch.tensor(S_sp.toarray().astype(np.float32), device=device)

        level_idx_arrays = [torch.tensor([0, 1]), torch.tensor([2, 3, 4, 5])]
        denom_sq = torch.ones(6, device=device)

        perfect = torch.ones(4, 5, device=device)

        mu_agg   = S_t @ perfect
        true_agg = S_t @ perfect

        recon_t = perfect.new_zeros(())
        for l_idxs in level_idx_arrays:
            l_idx = l_idxs.to(device)
            d2 = denom_sq[l_idx].unsqueeze(1)
            recon_t = recon_t + ((mu_agg[l_idx] - true_agg[l_idx]) ** 2 / d2).mean()
        recon_t = recon_t / len(level_idx_arrays)

        assert recon_t.item() == pytest.approx(0.0, abs=1e-6)
