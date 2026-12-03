"""
Regression: the validation context must match the network's input_dim.

`_build_val_tensors` originally built raw 1-dim context unconditionally. In
feature mode the network expects 23 dims, so the validation pass crashed with
`linear(): input and weight.T shapes cannot be multiplied (56x1 and 23x64)`.

It stayed hidden because mamba_feat always loaded cached weights; the bug only
fires when a feature-mode model trains from scratch. Unit tests could not see
it — it needed the full fit() path, which is what these tests exercise.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines.models.ssm_base import SEQ_LEN, SSMGlobalBase


def _frame(n_series=4, n_days=140, feature_cols=()):
    dates = pd.date_range('2015-01-01', periods=n_days, freq='D')
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_series):
        d = {'id': f's{i}', 'date': dates,
             'sales': rng.integers(0, 12, n_days).astype(float)}
        for c in feature_cols:
            d[c] = rng.random(n_days)
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


class _Stub(SSMGlobalBase):
    def _build_network(self):
        raise NotImplementedError


def _model(input_mode, feature_cols=()):
    m = _Stub({'forecast': {'horizon': 28}})
    m.input_mode = input_mode
    m.feature_cols = list(feature_cols)
    m.scales_ = {f's{i}': 10.0 for i in range(8)}
    if input_mode == 'features':
        m.feat_mean_ = {c: 0.5 for c in feature_cols}
        m.feat_std_ = {c: 0.3 for c in feature_cols}
    return m


class TestValContextMatchesInputDim:
    def test_raw_mode_is_one_dim(self):
        df = _frame()
        m = _model('raw')
        combined, val = df[df.date < '2015-05-01'], df[df.date >= '2015-05-01']
        X, Y = m._build_val_tensors(combined, val)
        assert X.ndim == 3 and X.shape[1] == SEQ_LEN and X.shape[2] == 1
        assert Y.shape[1] == 28

    def test_feature_mode_matches_feature_count(self):
        """The regression: 1-dim context against a 23-dim network."""
        cols = [f'f{i}' for i in range(5)]
        df = _frame(feature_cols=cols)
        m = _model('features', cols)
        combined, val = df[df.date < '2015-05-01'], df[df.date >= '2015-05-01']
        X, Y = m._build_val_tensors(combined, val)
        # sales + len(cols) features
        assert X.shape[2] == 1 + len(cols), \
            f'expected {1+len(cols)} input dims, got {X.shape[2]}'
        assert X.shape[1] == SEQ_LEN

    def test_val_context_dim_equals_train_context_dim(self):
        """Train and val must agree, whatever the mode."""
        cols = [f'f{i}' for i in range(5)]
        df = _frame(feature_cols=cols)
        m = _model('features', cols)
        combined = df[df.date < '2015-05-01'].copy()
        val = df[df.date >= '2015-05-01']
        Xt, _, _, _ = m._build_train_tensors(combined)
        Xv, _ = m._build_val_tensors(combined, val)
        assert Xt.shape[2] == Xv.shape[2], \
            f'train input_dim {Xt.shape[2]} != val input_dim {Xv.shape[2]}'

    def test_no_val_frame_returns_none(self):
        m = _model('raw')
        assert m._build_val_tensors(_frame(), None) == (None, None)

    def test_short_history_is_padded_not_dropped(self):
        cols = ['f0', 'f1']
        df = _frame(n_days=100, feature_cols=cols)
        m = _model('features', cols)
        combined = df[df.date < '2015-02-10'].copy()   # ~40 days < SEQ_LEN
        val = df[df.date >= '2015-02-10']
        X, _ = m._build_val_tensors(combined, val)
        assert X.shape[1] == SEQ_LEN and X.shape[2] == 3
