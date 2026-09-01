"""
Regression tests for known-future covariates.

The bug these pin down: FutureCovariates is built in fit() from train+val, so
it does not span the forecast horizon.  rows_for() used to clamp silently, so
every horizon day collapsed onto the last training day's calendar row — all 28
days reporting the same weekday — which defeats the whole point of a
known-future covariate while producing plausible-looking output.
"""
import numpy as np
import pandas as pd
import pytest

from m5_baselines.models.future_covariates import (
    FUTURE_COV_DIM, SOURCE_COLS, FutureCovariates,
)


def _frame(start='2016-01-01', n=60):
    d = pd.date_range(start, periods=n, freq='D')
    return pd.DataFrame({
        'date': d,
        'wday': ((np.arange(n) % 7) + 1),
        'month': d.month,
        'snap': (np.arange(n) % 3 == 0).astype(int),
        'has_event': (np.arange(n) % 11 == 0).astype(int),
        'is_sporting': 0, 'is_cultural': 0,
        'is_national': (np.arange(n) % 23 == 0).astype(int),
        'is_religious': 0,
    })


class TestMatrix:
    def test_dim_and_onehot(self):
        fc = FutureCovariates(_frame())
        assert fc.M.shape[1] == FUTURE_COV_DIM
        assert np.allclose(fc.M[:, :7].sum(axis=1), 1.0)

    def test_source_cols_are_declared(self):
        f = _frame()
        for c in SOURCE_COLS:
            assert c in f.columns, f'{c} missing from the documented SOURCE_COLS'

    def test_distinct_weekdays_are_distinct_rows(self):
        fc = FutureCovariates(_frame())
        rows = fc.rows_for(pd.date_range('2016-01-01', periods=7, freq='D'))
        assert len(np.unique(rows[:, :7], axis=0)) == 7


class TestOutOfRangeIsLoud:
    def test_raises_beyond_known_range(self):
        fc = FutureCovariates(_frame('2016-01-01', 30))
        future = pd.date_range('2016-03-01', periods=5, freq='D')
        with pytest.raises(KeyError, match='not in the covariate range'):
            fc.rows_for(future)

    def test_raises_on_interior_gap(self):
        """A missing interior date must also raise, not snap to a neighbour."""
        f = _frame('2016-01-01', 30)
        f = f[f['date'] != pd.Timestamp('2016-01-10')]
        fc = FutureCovariates(f)
        with pytest.raises(KeyError):
            fc.rows_for([pd.Timestamp('2016-01-10')])

    def test_non_strict_clamps_with_warning(self, caplog):
        fc = FutureCovariates(_frame('2016-01-01', 30))
        rows = fc.rows_for(pd.date_range('2016-03-01', periods=3, freq='D'),
                           strict=False)
        assert rows.shape == (3, FUTURE_COV_DIM)
        assert 'not in the covariate range' in caplog.text


class TestExtendFixesTheHorizon:
    def test_the_original_bug(self):
        """train+val covariates must not silently answer for the test horizon."""
        hist = _frame('2016-01-01', 40)
        horizon = _frame('2016-02-10', 28)
        fc = FutureCovariates(hist)
        with pytest.raises(KeyError):
            fc.rows_for(horizon['date'].to_numpy())

        ext = fc.extend(horizon)
        rows = ext.rows_for(horizon['date'].to_numpy())
        # the failure signature was ALL horizon days sharing one row
        assert len(np.unique(rows, axis=0)) > 1
        assert len(np.unique(rows[:, :7], axis=0)) == 7, 'all 7 weekdays present'

    def test_extend_preserves_history(self):
        hist = _frame('2016-01-01', 40)
        ext = FutureCovariates(hist).extend(_frame('2016-02-10', 28))
        assert np.allclose(ext.rows_for(hist['date'].to_numpy()),
                           FutureCovariates(hist).rows_for(hist['date'].to_numpy()))

    def test_extend_is_idempotent(self):
        hist = _frame('2016-01-01', 40)
        a = FutureCovariates(hist)
        b = a.extend(hist)
        assert len(a) == len(b)
        assert np.allclose(a.M, b.M)

    def test_dates_stay_sorted_after_merge(self):
        ext = FutureCovariates(_frame('2016-02-10', 28)).extend(_frame('2016-01-01', 40))
        assert (np.diff(ext.dates.astype('int64')) > 0).all()


class TestCovariatesSurviveTheStage2Handoff:
    """Stage-2 must not run the backbone in a no-covariate regime.

    The backbone's covariate head learns a weekday correction during Stage-1.
    If Stage-2 calls the network without future_cov that head contributes
    zero, Stage-2 tunes the shared weights to compensate, and predict() then
    re-supplies the covariates — a regime mismatch that corrupts the result
    while still producing plausible numbers.
    """

    def test_copy_model_state_carries_the_covariate_table(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
        from run_mamba_ablation import _copy_model_state

        class _Stub:
            def __init__(self):
                self.net = None
                self.scales_ = {'a': 1.0}
                self.history_ = None
                self.input_mode = 'raw'
                self.device = 'cpu'
                self.future_cov_enabled = False
                self.future_cov_ = None

        import torch.nn as nn
        src = _Stub()
        src.net = nn.Linear(2, 2)
        src.future_cov_enabled = True
        src.future_cov_ = FutureCovariates(_frame())
        dst = _Stub()
        _copy_model_state(src, dst)
        assert dst.future_cov_enabled is True
        assert dst.future_cov_ is not None, 'Stage-2 model would run with no covariates'
        assert len(dst.future_cov_) == len(src.future_cov_)

    def test_stage2_forward_sites_pass_future_cov(self):
        """Guard the call sites directly — a silent regression here is invisible.

        Parsed with ast rather than grepped, so multi-line calls and keyword
        expansion (**_fkw) are read correctly.
        """
        import ast
        import inspect
        from m5_baselines.models import mamba_recon, mamba_treescan

        for mod in (mamba_recon, mamba_treescan):
            tree = ast.parse(inspect.getsource(mod))
            bad = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                is_net = (isinstance(fn, ast.Attribute) and fn.attr == 'net'
                          and isinstance(fn.value, ast.Name) and fn.value.id == 'self')
                if not is_net:
                    continue
                # explicit future_cov=..., or **kwargs which may carry it
                kws = {k.arg for k in node.keywords}
                if 'future_cov' in kws or None in kws:
                    continue
                bad.append(f'{mod.__name__}:{node.lineno}')
            assert not bad, f'self.net called without future_cov at {bad}'
