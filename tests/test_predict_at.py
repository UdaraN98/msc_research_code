"""
SSMGlobalBase.predict_at: direct forecasts issued at arbitrary times from
known actuals (rolling-origin evaluation of the electricity stride study).

Pins down:
  * equivalence with predict() when the issue time is the end of history
    (every family, hourly covariates on and off; M5-style daily too);
  * no look-ahead: rows at or after the issue time never change a forecast;
  * the context really is the SEQ_LEN actuals before the issue time, scaled
    by the stored per-series scale, and the covariate block is the target
    hours' calendar;
  * loud failures (gap before the issue time, unfitted model, phase_aligned).
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines.models.future_covariates import HourlyCovariates
from m5_baselines.models.ssm_base import SEQ_LEN
from tests.test_hourly_covariates import FAMILIES, H, _cfg, _hourly_frame, _split, _Spy

HOUR = pd.Timedelta(hours=1)


def _fit(name, cov=True, stride=24, seed=0):
    torch.manual_seed(seed)
    f = _hourly_frame(n_series=3, days=12)
    tr, va, te = _split(f)
    m = FAMILIES[name](_cfg(name, cov=cov, stride=stride))
    m.fit(tr, val_df=va)
    return m, f, tr, va, te


@pytest.mark.parametrize('cov', [True, False])
@pytest.mark.parametrize('name', sorted(FAMILIES))
def test_matches_predict_at_end_of_history(name, cov):
    m, f, tr, va, te = _fit(name, cov=cov)
    ref = m.predict(te[['id', 'date']]).sort_values(['series_id', 'date'])
    # The full frame (incl. test actuals) is fine: rows >= issue time are unused.
    got = m.predict_at(f, [te['date'].min()]).sort_values(['series_id', 'date'])
    assert list(got['series_id']) == list(ref['series_id'])
    assert (got['date'].to_numpy() == ref['date'].to_numpy()).all()
    assert got['step'].tolist() == list(range(H)) * 3
    np.testing.assert_allclose(got['point_forecast'].to_numpy(),
                               ref['point_forecast'].to_numpy(), rtol=1e-5, atol=1e-5)


def test_matches_predict_daily_no_covariates():
    """The M5 layout (daily steps, default builder) works too."""
    torch.manual_seed(0)
    d = pd.date_range('2015-01-01', periods=200, freq='D')
    rng = np.random.default_rng(0)
    f = pd.concat([pd.DataFrame({'id': k, 'date': d,
                                 'sales': 3 + np.sin(2 * np.pi * d.dayofweek / 7)
                                 + rng.uniform(0, 1, len(d))}) for k in ('a', 'b')])
    hz = 28
    cfg = {'forecast': {'horizon': hz},
           'models': {'mlp_global': {'d_model': 16, 'n_layers': 1, 'epochs': 1}},
           'train': {'stride': 5, 'holdout_val': True}}
    test_start = d[-hz]
    val_start = test_start - pd.Timedelta(days=hz)
    tr, va = f[f['date'] < val_start], f[(f['date'] >= val_start) & (f['date'] < test_start)]
    te = f[f['date'] >= test_start]
    m = FAMILIES['mlp_global'](cfg)
    m.fit(tr, val_df=va)
    ref = m.predict(te[['id', 'date']]).sort_values(['series_id', 'date'])
    got = m.predict_at(f, [test_start]).sort_values(['series_id', 'date'])
    np.testing.assert_allclose(got['point_forecast'].to_numpy(),
                               ref['point_forecast'].to_numpy(), rtol=1e-5, atol=1e-5)


def test_step_comes_from_the_data_when_covariates_are_off():
    """elec_stride_*_nocov configs leave the builder at the M5 daily default;
    the hourly grid, not the builder, must set the target spacing."""
    torch.manual_seed(0)
    f = _hourly_frame(n_series=2, days=12)
    tr, va, te = _split(f)
    m = FAMILIES['mlp_global'](_cfg('mlp_global', builder=None, cov=False))
    m.fit(tr, val_df=va)
    ref = m.predict(te[['id', 'date']]).sort_values(['series_id', 'date'])
    issues = pd.date_range(te['date'].min() - 3 * HOUR, periods=4, freq='h')
    out = m.predict_at(f, issues)
    g = out[out['issue_time'] == issues[1]]
    assert list(g['date'].iloc[:H]) == list(pd.date_range(issues[1], periods=H, freq='h'))
    last = out[out['issue_time'] == issues[3]].sort_values(['series_id', 'date'])
    np.testing.assert_allclose(last['point_forecast'].to_numpy(),
                               ref['point_forecast'].to_numpy(), rtol=1e-5, atol=1e-5)


def test_step_must_match_the_covariate_builder():
    m, f, tr, va, te = _fit('mlp_global')            # hourly builder
    with pytest.raises(ValueError, match='covariate step'):
        m.predict_at(f, [te['date'].min()], step=pd.Timedelta(days=1))


def test_future_rows_never_change_a_forecast():
    m, f, tr, va, te = _fit('lstm_global')
    issues = pd.date_range(te['date'].min(), periods=6, freq='h')
    base = m.predict_at(f, issues)
    for k, tau in enumerate(issues):
        g = f.copy()
        g.loc[g['date'] >= tau, 'sales'] *= 50.0          # scramble the future
        out = m.predict_at(g, [tau])
        want = base[base['issue_time'] == tau]
        # equal up to batch-size float noise of the forward pass (MPS)
        np.testing.assert_allclose(out['point_forecast'].to_numpy(),
                                   want['point_forecast'].to_numpy(), rtol=1e-5, atol=1e-5)
    # ... and a change just before tau does move it (the context is live)
    g = f.copy()
    g.loc[g['date'] == issues[3] - HOUR, 'sales'] *= 50.0
    out = m.predict_at(g, [issues[3]])
    assert not np.allclose(out['point_forecast'].to_numpy(),
                           base[base['issue_time'] == issues[3]]['point_forecast'].to_numpy(),
                           rtol=1e-3, atol=1e-3)


def test_context_and_covariates_are_the_issue_times_own():
    m, f, tr, va, te = _fit('mlp_global')
    seen = []

    class Rec(_Spy):
        def forward(self, x, **kw):
            seen.append((x.cpu().numpy(), kw['future_cov'].cpu().numpy()))
            return self.net(x, **kw)

    m.net = Rec(m.net)
    issues = pd.date_range(te['date'].min() + 5 * HOUR, periods=4, freq='h')
    out = m.predict_at(f, issues)
    X = np.concatenate([s[0] for s in seen])
    FC = np.concatenate([s[1] for s in seen])
    assert X.shape == (3 * 4, SEQ_LEN, 1) and FC.shape == (3 * 4, H, 31)
    ids = sorted(f['id'].unique())
    for i, uid in enumerate(ids):
        s = f[f['id'] == uid].set_index('date')['sales']
        for k, tau in enumerate(issues):
            row = i * len(issues) + k
            want = s[(s.index < tau)].to_numpy()[-SEQ_LEN:] / m.scales_[uid]
            np.testing.assert_allclose(X[row, :, 0], want.astype(np.float32), rtol=1e-6)
            tgt = pd.date_range(tau, periods=H, freq='h')
            np.testing.assert_array_equal(FC[row], HourlyCovariates(
                pd.DataFrame({'date': tgt})).rows_for(tgt))
            got = out[(out['series_id'] == uid) & (out['issue_time'] == tau)]
            assert list(got['date']) == list(tgt)


def test_batching_does_not_change_results():
    m, f, tr, va, te = _fit('lstm_global')
    issues = pd.date_range(te['date'].min(), periods=24, freq='h')
    a = m.predict_at(f, issues, batch_size=4096)
    b = m.predict_at(f, issues, batch_size=7)
    pd.testing.assert_frame_equal(a[['series_id', 'issue_time', 'date', 'step']],
                                  b[['series_id', 'issue_time', 'date', 'step']])
    np.testing.assert_allclose(a['point_forecast'], b['point_forecast'], rtol=1e-5, atol=1e-5)


def test_gap_before_issue_time_raises():
    m, f, tr, va, te = _fit('mlp_global')
    tau = te['date'].min() + 3 * HOUR
    g = f[~((f['id'] == 'c1') & (f['date'] == tau - HOUR))]
    with pytest.raises(ValueError, match='no context row'):
        m.predict_at(g, [tau])


def test_unfitted_and_phase_aligned_raise():
    m = FAMILIES['mlp_global'](_cfg('mlp_global'))
    with pytest.raises(RuntimeError, match='fit'):
        m.predict_at(_hourly_frame(), [pd.Timestamp('2014-12-05')])
    m, f, tr, va, te = _fit('mlp_global')
    m.phase_aligned_predict = True
    with pytest.raises(NotImplementedError, match='phase_aligned'):
        m.predict_at(f, [te['date'].min()])
