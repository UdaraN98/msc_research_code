"""
Held-out validation, val side inputs, and early stopping (sprint item R1).

Two defects these pin down:

1. fit() built training windows from train+val, so windows whose targets fall
   in the val period were trained on and the per-epoch "val" loss was partly
   in-sample.  train.holdout_val now cuts training rows (and per-series scales)
   strictly before the first val date.
2. The val forward pass called self.net(bx) with no future covariates, so a
   covariate model's val curve was computed with its only day-of-week channel
   switched off.
"""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from m5_baselines.models.future_covariates import FUTURE_COV_DIM
from m5_baselines.models.ssm_base import SEQ_LEN, SSMGlobalBase

H = 28


def _frame(n_series=3, n_days=200, start='2015-01-01', spike_last=0):
    """Long frame with sales + covariate source columns.

    spike_last > 0 puts a large sale on the final `spike_last` days, so a scale
    computed from those days is distinguishable from one computed without them.
    """
    dates = pd.date_range(start, periods=n_days, freq='D')
    rng = np.random.default_rng(0)
    out = []
    for i in range(n_series):
        sales = rng.integers(1, 10, n_days).astype(float)
        if spike_last:
            sales[-spike_last:] = 1000.0
        out.append(pd.DataFrame({
            'id': f's{i}', 'date': dates, 'sales': sales,
            'wday': (dates.dayofweek + 1), 'month': dates.month,
            'snap': 0, 'has_event': 0, 'is_sporting': 0, 'is_cultural': 0,
            'is_national': 0, 'is_religious': 0,
        }))
    return pd.concat(out, ignore_index=True)


def _split(df):
    last = df['date'].max()
    first_val = last - pd.Timedelta(days=H - 1)
    return df[df['date'] < first_val], df[df['date'] >= first_val], first_val


class _Recorder(SSMGlobalBase):
    """Captures what fit() hands to the tensor builder and the training loop."""

    def _build_network(self):
        raise NotImplementedError

    def _build_train_tensors(self, rows):
        self.seen_rows = rows.copy()
        return super()._build_train_tensors(rows)

    def _train_loop(self, X, Y, **kw):
        self.seen_val = kw.get('val_data')


def _cfg(**train):
    return {'forecast': {'horizon': H}, 'train': train,
            'future_covariates': {'enabled': True}}


class TestHoldoutSplit:
    def test_default_still_trains_on_val_rows(self):
        """Default off = historical behaviour, so existing configs reproduce."""
        df = _frame()
        tr, va, first_val = _split(df)
        m = _Recorder(_cfg())
        m.fit(tr, val_df=va)
        assert m.seen_rows['date'].max() >= first_val

    def test_holdout_trains_strictly_before_val(self):
        df = _frame()
        tr, va, first_val = _split(df)
        m = _Recorder(_cfg(holdout_val=True))
        m.fit(tr, val_df=va)
        assert m.seen_rows['date'].max() < first_val
        # predict() context must still include the val period
        assert m.history_['date'].max() == va['date'].max()

    def test_holdout_scales_ignore_val(self):
        df = _frame(spike_last=5)            # spike only inside the val period
        tr, va, _ = _split(df)
        m_def = _Recorder(_cfg()); m_def.fit(tr, val_df=va)
        m_ho = _Recorder(_cfg(holdout_val=True)); m_ho.fit(tr, val_df=va)
        assert m_def.scales_['s0'] == 1000.0     # leaked from val
        assert m_ho.scales_['s0'] < 10.0         # train-only

    def test_early_stopping_without_holdout_is_refused(self):
        df = _frame()
        tr, va, _ = _split(df)
        m = _Recorder(_cfg(early_stopping={'enabled': True}))
        with pytest.raises(ValueError, match='holdout_val'):
            m.fit(tr, val_df=va)


class TestValSideInputs:
    def test_val_gets_future_covariates_for_val_dates(self):
        df = _frame()
        tr, va, _ = _split(df)
        m = _Recorder(_cfg(holdout_val=True))
        m.fit(tr, val_df=va)
        Xv, Yv, sidx, fc = m.seen_val
        assert sidx is None                         # conditioning off
        assert fc.shape == (Xv.shape[0], H, FUTURE_COV_DIM)
        expected = m.future_cov_.rows_for(np.sort(va['date'].unique()))
        assert np.allclose(fc[0].numpy(), expected)
        # 28 consecutive days must cover all seven weekdays
        assert len(np.unique(fc[0, :, :7].numpy(), axis=0)) == 7


# ── early stopping, end to end through the real _train_loop ─────────────────

class _ScriptedNet(nn.Module):
    """Train mode: an ordinary learnable output.  Eval mode: returns a scripted
    constant per call, so the val-loss sequence is known in advance.  Records
    whether future_cov reached the val pass and the weight at each val call."""

    def __init__(self, script):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.script = list(script)
        self.k = 0
        self.w_at_eval = []
        self.val_saw_fc = []

    def forward(self, x, future_cov=None):
        if self.training:
            return self.w * x[:, -H:, 0] + self.w
        self.val_saw_fc.append(future_cov is not None)
        self.w_at_eval.append(float(self.w.detach()))
        v = self.script[min(self.k, len(self.script) - 1)]
        self.k += 1
        return torch.full((x.shape[0], H), float(v))


class _Scripted(SSMGlobalBase):
    def __init__(self, cfg, script):
        super().__init__(cfg)
        self.script = script
        self.batch_size = 10_000         # one val batch per epoch
        self.epochs = 10
        self.device = torch.device('cpu')

    def _build_network(self):
        return _ScriptedNet(self.script)


class TestEarlyStopping:
    def _fit(self, es):
        df = _frame()
        tr, va, _ = _split(df)
        # val targets are real sales; scripted val loss = mean((c - y)^2) is
        # minimised where c is nearest the target level, so make the script
        # dip then rise: best at the 3rd epoch.
        script = [50.0, 20.0, 0.5, 20.0, 50.0, 80.0, 90.0, 95.0, 99.0, 99.0]
        train = {'holdout_val': True}
        if es:
            train['early_stopping'] = {'enabled': True, 'patience': 2}
        m = _Scripted(_cfg(**train), script)
        m.fit(tr, val_df=va)
        return m

    def test_stops_after_patience_and_restores_best(self):
        m = self._fit(es=True)
        assert m.best_epoch_ == 3
        assert len(m.val_curve_) == 5          # epochs 4, 5 fail -> stop
        # non-vacuous: training moved the weight after the best epoch ...
        assert m.net.w_at_eval[4] != pytest.approx(m.net.w_at_eval[2])
        # ... and the restore put it back
        assert float(m.net.w.detach()) == pytest.approx(m.net.w_at_eval[2])

    def test_without_es_runs_all_epochs_but_records_best(self):
        m = self._fit(es=False)
        assert len(m.val_curve_) == 10
        assert m.best_epoch_ == 3

    def test_val_pass_receives_future_cov(self):
        m = self._fit(es=False)
        assert all(m.net.val_saw_fc)
