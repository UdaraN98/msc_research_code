"""
Hourly known-future covariates (electricity, P = 24) and the config hook
`future_covariates.builder: m5_daily | hourly`.

Pins down:
  * HourlyCovariates layout (hour one-hot 0-23, weekday one-hot 24-30), its
    strictness (raise on unknown timestamps) and extend()/merge().
  * The default builder is the M5 daily one, so configs without the key are
    untouched (the pre-existing suite covers that path end to end).
  * predict() lays the horizon out in the builder's own step: hours for the
    hourly builder.  With the old hard-coded one-day step the covariate block
    would be 24 DAYS, outside the extended range — a KeyError at best.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines.models.future_covariates import (
    COVARIATE_BUILDERS, FUTURE_COV_DIM, HOURLY_COV_DIM, FutureCovariates,
    HourlyCovariates, get_builder,
)
from m5_baselines.models.lstm_global import LSTMGlobalModel
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mlp_global import MLPGlobalModel
from m5_baselines.models.patchtst_global import PatchTSTGlobalModel
from m5_baselines.models.s4_global import S4GlobalModel
from m5_baselines.models.ssm_base import SEQ_LEN

H = 24


def _hours(start='2014-12-01', n=24 * 14):
    return pd.DataFrame({'date': pd.date_range(start, periods=n, freq='h')})


class TestHourlyMatrix:
    def test_dim_and_onehots(self):
        hc = HourlyCovariates(_hours())
        assert hc.M.shape == (24 * 14, HOURLY_COV_DIM) == (24 * 14, 31)
        assert np.allclose(hc.M[:, :24].sum(1), 1) and np.allclose(hc.M[:, 24:].sum(1), 1)

    def test_known_values(self):
        hc = HourlyCovariates(_hours())
        r = hc.rows_for(pd.to_datetime(['2014-12-08 05:00', '2014-12-14 23:00']))
        # 2014-12-08 is a Monday, 2014-12-14 a Sunday
        assert np.flatnonzero(r[0]).tolist() == [5, 24 + 0]
        assert np.flatnonzero(r[1]).tolist() == [23, 24 + 6]

    def test_order_and_duplicates_do_not_matter(self):
        f = _hours()
        a = HourlyCovariates(f)
        b = HourlyCovariates(pd.concat([f, f]).sample(frac=1, random_state=0))
        assert np.array_equal(a.dates, b.dates) and np.array_equal(a.M, b.M)

    def test_off_hour_timestamps_raise(self):
        f = pd.DataFrame({'date': pd.to_datetime(['2014-12-01 00:00', '2014-12-01 00:15'])})
        with pytest.raises(ValueError, match='on the hour'):
            HourlyCovariates(f)

    def test_needs_no_source_columns(self):
        assert HourlyCovariates.source_cols == ()
        assert HourlyCovariates.step == pd.Timedelta(hours=1)


class TestHourlyStrictness:
    def test_outside_range_raises(self):
        hc = HourlyCovariates(_hours())
        with pytest.raises(KeyError, match='Extend'):
            hc.rows_for(pd.date_range(hc.dates[-1], periods=3, freq='h'))

    def test_missing_hour_inside_range_raises(self):
        f = _hours()
        hc = HourlyCovariates(f[f['date'] != pd.Timestamp('2014-12-02 07:00')])
        with pytest.raises(KeyError):
            hc.rows_for(pd.to_datetime(['2014-12-02 07:00']))

    def test_extend_covers_the_horizon(self):
        hc = HourlyCovariates(_hours())
        horizon = pd.date_range(hc.dates[-1] + np.timedelta64(1, 'h'), periods=H, freq='h')
        ext = hc.extend(pd.DataFrame({'date': horizon}))
        assert type(ext) is HourlyCovariates
        rows = ext.rows_for(horizon)
        assert (rows[:, :24].argmax(1) == horizon.hour).all()
        assert (rows[:, 24:].argmax(1) == horizon.dayofweek).all()
        assert len(ext) == len(hc) + H

    def test_merge_refuses_another_builder(self):
        d = pd.DataFrame({'date': pd.date_range('2014-12-01', periods=10, freq='D')})
        with pytest.raises(TypeError, match='cannot merge'):
            HourlyCovariates(_hours()).merge(FutureCovariates(d))


class TestRegistry:
    def test_default_is_m5_daily(self):
        assert get_builder() is FutureCovariates
        assert get_builder(None) is FutureCovariates
        assert get_builder('m5_daily') is FutureCovariates
        assert FutureCovariates.dim == FUTURE_COV_DIM == 15
        assert FutureCovariates.step == pd.Timedelta(days=1)

    def test_hourly(self):
        assert get_builder('hourly') is HourlyCovariates
        assert set(COVARIATE_BUILDERS) == {'m5_daily', 'hourly', 'daily', 'weekday'}

    def test_unknown_is_loud(self):
        with pytest.raises(ValueError, match='builder'):
            get_builder('weekly')

    def test_daily_extend_keeps_its_type(self):
        d = pd.DataFrame({'date': pd.date_range('2016-01-01', periods=30, freq='D'),
                          'wday': 1, 'month': 1})
        fc = FutureCovariates(d.iloc[:20]).extend(d.iloc[20:])
        assert type(fc) is FutureCovariates and len(fc) == 30


FAMILIES = {'mamba_global': MambaGlobalModel, 's4_global': S4GlobalModel,
            'lstm_global': LSTMGlobalModel, 'mlp_global': MLPGlobalModel,
            'patchtst_global': PatchTSTGlobalModel}


def _cfg(name, builder='hourly', cov=True, stride=24):
    fc = {'enabled': cov}
    if builder is not None:
        fc['builder'] = builder
    return {'forecast': {'horizon': H},
            'models': {name: {'d_model': 16, 'n_layers': 1, 'd_state': 4,
                              'epochs': 1, 'scan_mode': 'parallel'}},
            'train': {'stride': stride, 'holdout_val': True},
            'future_covariates': fc}


@pytest.mark.parametrize('name', sorted(FAMILIES))
class TestModelHook:
    def test_default_builder_and_dim(self, name):
        m = FAMILIES[name](_cfg(name, builder=None))
        assert m.future_cov_builder == 'm5_daily'
        assert m.future_cov_cls is FutureCovariates
        assert m.future_cov_dim == FUTURE_COV_DIM

    def test_hourly_builder_sets_dim_and_head(self, name):
        m = FAMILIES[name](_cfg(name))
        assert m.future_cov_cls is HourlyCovariates
        assert m.future_cov_dim == HOURLY_COV_DIM
        net = m._build_network()
        assert net.future_head.in_features == m.d_model + HOURLY_COV_DIM

    def test_unknown_builder_fails_at_construction(self, name):
        with pytest.raises(ValueError, match='builder'):
            FAMILIES[name](_cfg(name, builder='weekly'))


def _hourly_frame(n_series=2, days=12, start='2014-12-01'):
    dates = pd.date_range(start, periods=24 * days, freq='h')
    rng = np.random.default_rng(0)
    out = []
    for i in range(n_series):
        base = 5 + 3 * np.sin(2 * np.pi * dates.hour / 24)
        out.append(pd.DataFrame({'id': f'c{i}', 'date': dates,
                                 'sales': base + rng.uniform(0, 1, len(dates))}))
    return pd.concat(out, ignore_index=True)


def _split(f):
    last = f['date'].max()
    test_start = last - pd.Timedelta(hours=H - 1)
    val_start = test_start - pd.Timedelta(hours=H)
    return (f[f['date'] < val_start], f[(f['date'] >= val_start) & (f['date'] < test_start)],
            f[f['date'] >= test_start])


class _Spy(torch.nn.Module):
    """Wraps a network and records the future_cov each forward receives."""

    def __init__(self, net):
        super().__init__()
        self.net, self.seen = net, []

    def forward(self, x, **kw):
        self.seen.append(kw.get('future_cov'))
        return self.net(x, **kw)


@pytest.mark.parametrize('name', ['lstm_global', 'mlp_global'])
class TestHourlyFitPredict:
    def test_fit_predict_feeds_the_test_hours_calendar(self, name):
        torch.manual_seed(0)
        tr, va, te = _split(_hourly_frame())
        m = FAMILIES[name](_cfg(name))
        m.fit(tr, val_df=va)                # bare id/date/sales frame is enough
        m.net = _Spy(m.net)
        preds = m.predict(te[['id', 'date']])
        assert len(preds) == 2 * H
        assert preds.groupby('series_id')['date'].apply(
            lambda d: list(d) == sorted(te['date'].unique())).all()
        expected = HourlyCovariates(te).rows_for(np.sort(te['date'].unique()))
        assert len(m.net.seen) == 2
        for fc in m.net.seen:
            assert fc.shape == (1, H, HOURLY_COV_DIM)
            np.testing.assert_array_equal(fc[0].cpu().numpy(), expected)

    def test_training_windows_get_their_own_target_hours(self, name):
        tr, va, _ = _split(_hourly_frame(n_series=1))
        m = FAMILIES[name](_cfg(name, stride=7))
        m.scales_ = {'c0': 1.0}
        m.future_cov_ = HourlyCovariates(tr)
        X, Y, _, FC = m._build_train_tensors(tr.sort_values('date'))
        dates = np.sort(tr['date'].unique())
        # window w (start 7w) targets hours [7w + SEQ_LEN, 7w + SEQ_LEN + H)
        for w in (0, 3):
            tgt = dates[7 * w + SEQ_LEN: 7 * w + SEQ_LEN + H]
            np.testing.assert_array_equal(FC[w].numpy(), m.future_cov_.rows_for(tgt))

    def test_cov_off_ignores_the_builder(self, name):
        tr, va, te = _split(_hourly_frame())
        m = FAMILIES[name](_cfg(name, cov=False))
        m.fit(tr, val_df=va)
        assert m.future_cov_ is None
        assert len(m.predict(te)) == 2 * H
