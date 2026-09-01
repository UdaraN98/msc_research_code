"""Torch/MPS post-hoc reconciliation vs the float64 NumPy reference."""
import numpy as np
import pytest
import torch
from scipy import sparse

from m5_baselines.models.posthoc_reconciliation import reconcile as rec_np
from m5_baselines.models.reconcile_torch import (
    SummingOperator, reconcile_torch, _WoodburyInverse, _shrinkage_lambda,
)

DEVICES = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else [])


def _S():
    """total -> 2 groups -> 6 leaves, plus a duplicated leaf level."""
    rows = [
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
    ] + np.eye(6, dtype=int).tolist()
    return sparse.csr_matrix(np.array(rows, dtype=float))


def _correlated_residuals(n, T, seed=0):
    """Residuals with genuine cross-series correlation.

    Matters because the shrinkage estimator drives lambda to 1.0 on iid noise,
    which zeroes the low-rank term and leaves Woodbury untested.
    """
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 1.0, (1, T))
    return (rng.normal(0, 0.3, (n, T)) + common).astype(np.float64)


class TestSummingOperator:
    @pytest.mark.parametrize('device', DEVICES)
    def test_matvec_matches_dense(self, device):
        S = _S()
        op = SummingOperator(S, device=device)
        x = torch.arange(6 * 3, dtype=torch.float32, device=device).reshape(6, 3)
        got = op.matvec(x).cpu().numpy()
        assert np.allclose(got, S.toarray() @ x.cpu().numpy(), atol=1e-5)

    @pytest.mark.parametrize('device', DEVICES)
    def test_rmatvec_matches_dense(self, device):
        S = _S()
        op = SummingOperator(S, device=device)
        y = torch.arange(9 * 2, dtype=torch.float32, device=device).reshape(9, 2)
        got = op.rmatvec(y).cpu().numpy()
        assert np.allclose(got, S.toarray().T @ y.cpu().numpy(), atol=1e-5)

    def test_rejects_non_binary_S(self):
        S = sparse.csr_matrix(np.array([[2.0, 0.0], [0.0, 1.0]]))
        with pytest.raises(ValueError, match='all-ones'):
            SummingOperator(S)

    @pytest.mark.parametrize('device', DEVICES)
    def test_preconditioner_diagonal(self, device):
        S = _S()
        op = SummingOperator(S, device=device)
        w = torch.rand(9, dtype=torch.float32, device=device) + 0.5
        got = op.col_weight_sums(w).cpu().numpy()
        Sd = S.toarray()
        want = np.diag(Sd.T @ np.diag(w.cpu().numpy()) @ Sd)
        assert np.allclose(got, want, atol=1e-4)


class TestAgreesWithNumpyReference:
    """float64 on CPU must reproduce the dense float64 reference."""

    @pytest.mark.parametrize('method', ['ols', 'wls_struct'])
    def test_diagonal_methods(self, method):
        S = _S()
        rng = np.random.default_rng(1)
        y = S @ (rng.random((6, 4)) * 10) + rng.normal(0, 1.0, (9, 4))
        a = rec_np(y, S, method=method, non_negative=False)
        b = reconcile_torch(y, S, method=method, dtype=torch.float64,
                            tol=1e-12, max_iter=1000, non_negative=False)
        rel = np.abs(a - b).max() / max(np.abs(a).max(), 1e-12)
        assert rel < 1e-9, f'relative diff {rel:.2e}'

    @pytest.mark.parametrize('method', ['wls_var', 'mint_shrink'])
    def test_residual_methods_with_correlation(self, method):
        S = _S()
        rng = np.random.default_rng(2)
        y = S @ (rng.random((6, 4)) * 10) + rng.normal(0, 1.0, (9, 4))
        res = _correlated_residuals(9, 40, seed=3)
        a = rec_np(y, S, method=method, residuals=res, non_negative=False)
        b = reconcile_torch(y, S, method=method, residuals=res,
                            dtype=torch.float64, tol=1e-12, max_iter=2000,
                            non_negative=False)
        rel = np.abs(a - b).max() / max(np.abs(a).max(), 1e-12)
        assert rel < 1e-8, f'relative diff {rel:.2e}'


class TestWoodbury:
    def test_low_rank_term_is_actually_exercised(self):
        """Correlated residuals must give lambda < 1, or Woodbury is a no-op."""
        R = torch.tensor(_correlated_residuals(30, 40, seed=4))
        lam = _shrinkage_lambda(R)
        assert 0.0 < lam < 1.0, f'lambda={lam} leaves the low-rank term untested'

    def test_matches_explicit_dense_inverse(self):
        R = torch.tensor(_correlated_residuals(25, 40, seed=5))
        lam = _shrinkage_lambda(R)
        wi = _WoodburyInverse(R, lam)
        n, T = R.shape
        # rebuild W densely and invert it directly
        W = torch.diag(wi.d) + wi.U @ wi.U.T
        v = torch.randn(n, 3, dtype=R.dtype)
        got = wi(v)
        want = torch.linalg.solve(W, v)
        assert torch.allclose(got, want, atol=1e-8), \
            f'max diff {(got - want).abs().max():.2e}'

    def test_handles_lambda_zero_without_singularity(self):
        R = torch.tensor(_correlated_residuals(10, 20, seed=6))
        wi = _WoodburyInverse(R, lam=0.0)      # would make D̃ singular unclamped
        out = wi(torch.randn(10, 2, dtype=R.dtype))
        assert torch.isfinite(out).all()


@pytest.mark.skipif('mps' not in DEVICES, reason='MPS unavailable')
class TestMPS:
    @pytest.mark.parametrize('method', ['bu', 'ols', 'wls_struct', 'wls_var', 'mint_shrink'])
    def test_mps_close_to_reference(self, method):
        S = _S()
        rng = np.random.default_rng(7)
        y = S @ (rng.random((6, 4)) * 10) + rng.normal(0, 1.0, (9, 4))
        res = _correlated_residuals(9, 40, seed=8)
        kw = {'residuals': res} if method in ('wls_var', 'mint_shrink') else {}
        np_kw = dict(kw)
        if method == 'bu':
            kw['bottom_rows'] = np.arange(3, 9)
            np_kw['bottom_rows'] = np.arange(3, 9)
        a = rec_np(y, S, method=method, non_negative=False, **np_kw)
        b = reconcile_torch(y, S, method=method, device='mps',
                            dtype=torch.float32, non_negative=False, **kw)
        rel = np.abs(a - b).max() / max(np.abs(a).max(), 1e-12)
        assert rel < 1e-2, f'{method}: relative diff {rel:.2e}'

    def test_no_float64_reaches_mps(self):
        """MPS has no float64; passing it must fail loudly, not silently downcast."""
        S = _S()
        y = np.random.default_rng(9).random((9, 2))
        with pytest.raises(Exception):
            reconcile_torch(y, S, method='ols', device='mps', dtype=torch.float64)


class TestApi:
    def test_bu_requires_bottom_rows(self):
        with pytest.raises(ValueError, match='requires bottom_rows'):
            reconcile_torch(np.zeros((9, 2)), _S(), method='bu')

    def test_unknown_method(self):
        with pytest.raises(ValueError, match='unknown method'):
            reconcile_torch(np.zeros((9, 2)), _S(), method='nope')

    def test_non_negative_clamps(self):
        S = _S()
        y = -np.ones((9, 2)) * 5
        out = reconcile_torch(y, S, method='ols', non_negative=True)
        assert (out >= 0).all()
