"""
The `daily` covariate builder (NN5: day-of-week + month from the date alone)
and the M5_DEVICE override.

Pins down:
  * DailyCovariates layout (weekday one-hot 0-6 with Monday = 0, month sin/cos
    7-8), strictness, and that it needs no source columns;
  * m5_daily is NOT usable on a bare id/date/sales frame (fit() demands its M5
    columns), which is why `daily` exists;
  * a model with builder 'daily' fits on a bare daily frame, and predict_at
    feeds each issue time's own target-day calendar;
  * M5_DEVICE forces the device; unset keeps the default selection.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines import device as D
from m5_baselines.models.future_covariates import (
    DAILY_COV_DIM, DailyCovariates, FutureCovariates, get_builder,
)
from m5_baselines.models.lstm_global import LSTMGlobalModel
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mlp_global import MLPGlobalModel
from m5_baselines.models.s4_global import S4GlobalModel

H = 28
FAMILIES = {'mamba_global': MambaGlobalModel, 's4_global': S4GlobalModel,
            'lstm_global': LSTMGlobalModel, 'mlp_global': MLPGlobalModel}


def _days(start='1997-01-06', n=60):
    return pd.DataFrame({'date': pd.date_range(start, periods=n, freq='D')})


class TestDailyMatrix:
    def test_dim_and_onehot(self):
        dc = DailyCovariates(_days())
        assert dc.M.shape == (60, DAILY_COV_DIM) == (60, 9)
        assert np.allclose(dc.M[:, :7].sum(1), 1)

    def test_known_values(self):
        dc = DailyCovariates(_days('1997-01-06', 14))     # a Monday in January
        r = dc.rows_for(pd.to_datetime(['1997-01-06', '1997-01-12']))
        assert r[0, 0] == 1 and r[1, 6] == 1               # Monday = 0, Sunday = 6
        assert r[0, 7] == pytest.approx(np.sin(2 * np.pi / 12))
        assert r[0, 8] == pytest.approx(np.cos(2 * np.pi / 12))

    def test_same_weekday_columns_as_dayofweek(self):
        d = _days(n=21)
        M = DailyCovariates(d).M
        assert (M[:, :7].argmax(1) == d['date'].dt.dayofweek.to_numpy()).all()

    def test_off_midnight_raises(self):
        with pytest.raises(ValueError, match='midnight'):
            DailyCovariates(pd.DataFrame({'date': [pd.Timestamp('1997-01-06 12:00')]}))

    def test_strict_and_extend(self):
        dc = DailyCovariates(_days(n=10))
        with pytest.raises(KeyError):
            dc.rows_for(pd.to_datetime(['1997-03-01']))
        ext = dc.extend(_days('1997-01-16', 5))
        assert type(ext) is DailyCovariates and len(ext) == 15

    def test_registry_and_class_attributes(self):
        assert get_builder('daily') is DailyCovariates
        assert get_builder() is FutureCovariates             # default unchanged
        assert DailyCovariates.source_cols == ()
        assert DailyCovariates.step == pd.Timedelta(days=1) and DailyCovariates.freq == 'D'


def _cfg(name, builder='daily', cov=True, stride=5):
    fc = {'enabled': cov}
    if builder is not None:
        fc['builder'] = builder
    return {'forecast': {'horizon': H},
            'models': {name: {'d_model': 16, 'n_layers': 1, 'd_state': 4,
                              'epochs': 1, 'scan_mode': 'parallel'}},
            'train': {'stride': stride, 'holdout_val': True},
            'future_covariates': fc}


def _frame(n_series=2, days=250, start='1996-03-18'):
    dates = pd.date_range(start, periods=days, freq='D')
    rng = np.random.default_rng(0)
    return pd.concat([pd.DataFrame({'id': f'T{i + 1}', 'date': dates,
                                    'sales': 5 + 3 * np.sin(2 * np.pi * dates.dayofweek / 7)
                                    + rng.uniform(0, 1, days)})
                      for i in range(n_series)], ignore_index=True)


@pytest.mark.parametrize('name', sorted(FAMILIES))
def test_daily_builder_sets_dim_and_head(name):
    m = FAMILIES[name](_cfg(name))
    assert m.future_cov_cls is DailyCovariates and m.future_cov_dim == DAILY_COV_DIM
    assert m._build_network().future_head.in_features == m.d_model + DAILY_COV_DIM


def test_m5_daily_rejects_a_bare_frame():
    """Why `daily` exists: m5_daily needs M5's engineered calendar columns."""
    f = _frame()
    m = MLPGlobalModel(_cfg('mlp_global', builder='m5_daily'))
    with pytest.raises(ValueError, match='lacks'):
        m.fit(f[f['date'] < '1996-10-01'], val_df=f[f['date'] >= '1996-10-01'])


class _Spy(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net, self.seen = net, []

    def forward(self, x, **kw):
        self.seen.append(kw.get('future_cov'))
        return self.net(x, **kw)


@pytest.mark.parametrize('name', ['lstm_global', 'mlp_global'])
def test_fit_and_predict_at_feed_each_issue_days_calendar(name):
    torch.manual_seed(0)
    f = _frame()
    val_start = f['date'].max() - pd.Timedelta(days=2 * H + 6)
    tr, va = f[f['date'] < val_start], f[f['date'] >= val_start]
    m = FAMILIES[name](_cfg(name))
    m.fit(tr, val_df=va)                          # a bare id/date/sales frame is enough
    issues = pd.date_range(val_start + pd.Timedelta(days=H), periods=7, freq='D')
    m.net = _Spy(m.net)
    p = m.predict_at(f, issues)
    assert len(p) == 2 * 7 * H
    fc = torch.cat([s.cpu() for s in m.net.seen]).numpy()      # (series*issues, H, 9)
    for k, tau in enumerate(issues):
        want = DailyCovariates(_days(tau, H)).M
        np.testing.assert_array_equal(fc[k], want)          # first series, issue k
        assert fc[k][0, :7].argmax() == tau.dayofweek


class TestDeviceOverride:
    def test_unset_keeps_default(self, monkeypatch):
        monkeypatch.delenv(D.DEVICE_ENV, raising=False)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
        assert D.setup_device().type == 'mps'

    def test_cpu_wins_over_available_mps(self, monkeypatch):
        monkeypatch.setenv(D.DEVICE_ENV, 'CPU')
        monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
        assert D.setup_device().type == 'cpu'

    def test_model_picks_it_up(self, monkeypatch):
        monkeypatch.setenv(D.DEVICE_ENV, 'cpu')
        assert MLPGlobalModel(_cfg('mlp_global')).device.type == 'cpu'

    def test_bad_values_are_loud(self, monkeypatch):
        monkeypatch.setenv(D.DEVICE_ENV, 'tpu')
        with pytest.raises(ValueError, match='expected one of'):
            D.setup_device()
        monkeypatch.setenv(D.DEVICE_ENV, 'cuda')
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        with pytest.raises(RuntimeError, match='not available'):
            D.setup_device()


class TestWeekdayOnly:
    def test_is_the_weekday_block_of_daily(self):
        d = _days(n=400)
        wd = get_builder('weekday')(d)
        assert wd.dim == wd.M.shape[1] == 7
        assert np.array_equal(wd.M, DailyCovariates(d).M[:, :7])
        assert get_builder('weekday').source_cols == ()
        assert type(wd.extend(_days('1999-01-04', 30))) is type(wd)
