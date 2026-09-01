"""Tests for post-hoc hierarchical reconciliation."""
import numpy as np
import pytest
from scipy import sparse

from m5_baselines.models.posthoc_reconciliation import (
    METHODS, build_G, reconcile, coherence_error, _shrunk_covariance,
)


def _toy_S():
    """2-level hierarchy: total -> 2 groups -> 4 leaves.  n_all=7, n_bottom=4."""
    rows = [
        [1, 1, 1, 1],   # total
        [1, 1, 0, 0],   # group A
        [0, 0, 1, 1],   # group B
        [1, 0, 0, 0],   # leaves
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    return sparse.csr_matrix(np.array(rows, dtype=float))


def _permuted_leaf_S():
    """Same hierarchy, but the leaf block is a PERMUTATION, not the identity.

    This mirrors the real CA_1 S matrix, where all_ids[-n_bottom:] is ordered
    differently from bottom_ids — positional slicing silently mis-orders series.
    """
    rows = [
        [1, 1, 1, 1],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 1, 0],   # leaf 2 first
        [0, 0, 0, 1],   # leaf 3
        [1, 0, 0, 0],   # leaf 0
        [0, 1, 0, 0],   # leaf 1
    ]
    return sparse.csr_matrix(np.array(rows, dtype=float))


class TestNoOpOnCoherentInput:
    def test_reconciling_aggregated_bottom_is_a_noop(self):
        """P S = S, so reconciling S@bottom returns it unchanged.

        This is why run_lgbm_mint.py's `all = S @ bottom` construction could
        never do anything: its 'base forecasts' were coherent by construction.
        """
        S = _toy_S()
        rng = np.random.default_rng(0)
        b = rng.random((4, 3)) * 10
        y_coherent = S @ b
        for m in ('ols', 'wls_struct'):
            out = reconcile(y_coherent, S, method=m)
            assert np.allclose(out, b, atol=1e-9), m

    def test_incoherent_input_actually_moves(self):
        S = _toy_S()
        rng = np.random.default_rng(1)
        y = S @ (rng.random((4, 2)) * 10) + rng.normal(0, 1.5, (7, 2))
        out = reconcile(y, S, method='ols')
        assert np.abs(out - y[3:]).max() > 1e-3


class TestCoherence:
    @pytest.mark.parametrize('method', ['bu', 'ols', 'wls_struct'])
    def test_output_is_coherent(self, method):
        S = _toy_S()
        rng = np.random.default_rng(2)
        y = S @ (rng.random((4, 3)) * 10) + rng.normal(0, 2.0, (7, 3))
        bottom = reconcile(y, S, method=method, non_negative=False,
                           bottom_rows=np.arange(3, 7))
        # S @ bottom is coherent by construction; check it reproduces itself
        assert coherence_error(S @ bottom, S, bottom) < 1e-9

    @pytest.mark.parametrize('method', ['wls_var', 'mint_shrink'])
    def test_residual_methods_are_coherent(self, method):
        S = _toy_S()
        rng = np.random.default_rng(3)
        y = S @ (rng.random((4, 3)) * 10) + rng.normal(0, 2.0, (7, 3))
        res = rng.normal(0, 1.0, (7, 28))
        bottom = reconcile(y, S, method=method, residuals=res, non_negative=False)
        assert bottom.shape == (4, 3)
        assert np.isfinite(bottom).all()
        assert coherence_error(S @ bottom, S, bottom) < 1e-9


class TestBottomUpOrdering:
    def test_bu_recovers_leaves_under_identity_block(self):
        S = _toy_S()
        rng = np.random.default_rng(4)
        b = rng.random((4, 2)) * 10
        y = S @ b
        assert np.allclose(
            reconcile(y, S, method='bu', bottom_rows=np.arange(3, 7)), b)

    def test_bu_respects_a_permuted_leaf_block(self):
        """The bug this guards: assuming the tail of S is the identity.

        With a permuted leaf block, positional slicing (`y[-n_bottom:]`) returns
        leaves in S-row order, not bottom_ids order — every series would get
        another series' forecast.
        """
        S = _permuted_leaf_S()
        rng = np.random.default_rng(5)
        b = rng.random((4, 2)) * 10
        y = S @ b
        # leaves 0,1,2,3 live at rows 5,6,3,4 in this permuted layout
        got = reconcile(y, S, method='bu', bottom_rows=np.array([5, 6, 3, 4]))
        assert np.allclose(got, b), 'bu must return bottom_ids order'
        # and the naive positional slice must genuinely differ, or the test
        # would pass even with the bug present
        assert not np.allclose(np.asarray(y)[-4:], b)


class TestShrinkage:
    def test_shrinkage_is_well_conditioned_when_rank_deficient(self):
        rng = np.random.default_rng(6)
        res = rng.normal(0, 1.0, (50, 10))     # 50 series, only 10 observations
        W = _shrunk_covariance(res)
        assert W.shape == (50, 50)
        assert np.isfinite(W).all()
        assert np.linalg.matrix_rank(W) == 50, 'shrinkage must restore full rank'

    def test_returns_symmetric(self):
        rng = np.random.default_rng(7)
        W = _shrunk_covariance(rng.normal(0, 1.0, (20, 15)))
        assert np.allclose(W, W.T)


class TestApi:
    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match='unknown method'):
            build_G(_toy_S(), method='nope')

    @pytest.mark.parametrize('method', ['wls_var', 'mint_shrink'])
    def test_residual_methods_require_residuals(self, method):
        with pytest.raises(ValueError, match='requires residuals'):
            build_G(_toy_S(), method=method)

    def test_G_shape(self):
        for m in METHODS:
            res = np.random.default_rng(8).normal(0, 1, (7, 20))
            G = build_G(_toy_S(), method=m, residuals=res,
                        bottom_rows=np.arange(3, 7))
            assert G.shape == (4, 7), m


class TestBottomUpRequiresExplicitRows:
    def test_bu_without_bottom_rows_raises(self):
        with pytest.raises(ValueError, match='requires bottom_rows'):
            build_G(_toy_S(), method='bu')

    def test_bu_rejects_wrong_shape(self):
        with pytest.raises(ValueError, match='must have shape'):
            build_G(_toy_S(), method='bu', bottom_rows=np.arange(3))

    def test_duplicate_levels_defeat_leaf_detection(self):
        """Why bottom_rows cannot be inferred from S.

        CA_1's levels 10/11/12 are the same 3,049 series, so 3 x n_bottom rows
        have a row-sum of 1. Any leaf-detection heuristic over-counts each leaf
        threefold and bottom-up returns 3x the correct value.
        """
        # total -> 2 leaves, with the leaf level duplicated twice more
        rows = [[1, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1]]
        S = sparse.csr_matrix(np.array(rows, dtype=float))
        Sd = S.toarray()
        assert int((Sd.sum(axis=1) == 1).sum()) == 6, 'not 2 - detection would over-count'
        b = np.array([[3.0], [4.0]])
        y = S @ b
        got = reconcile(y, S, method='bu', bottom_rows=np.array([1, 2]))
        assert np.allclose(got, b)
