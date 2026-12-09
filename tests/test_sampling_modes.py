"""
train.sampling: where training windows start (remedy comparison).

  grid          : starts 0, s, 2s, ...  (historical; must stay bit-identical)
  random_offset : the stride grid shifted by a per-series offset in [0, s)
  uniform       : as many starts as grid, drawn uniformly per series

Pins down: grid unchanged (against an independent re-implementation of the
old loop), the weekday phases each mode trains (checked against
phase_lock.trained_phases), window counts, determinism per seed, and
x / y / series_idx / future-covariate alignment, including with max_windows.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines.models.ssm_base import SEQ_LEN, SSMGlobalBase
from m5_baselines.phase_lock import trained_phases

H = 28
P = 7
START = pd.Timestamp('2015-01-01')


def _frame(n_series=3, n_days=200):
    """sales = 1000*i + t + 1, so a raw value identifies its series and day."""
    dates = pd.date_range(START, periods=n_days, freq='D')
    out = []
    for i in range(n_series):
        out.append(pd.DataFrame({
            'id': f'FOODS_1_{i:03d}_CA_1_validation', 'date': dates,
            'sales': 1000.0 * i + np.arange(n_days) + 1.0,
            'wday': (dates.dayofweek + 1), 'month': dates.month,
            'snap': 0, 'has_event': 0, 'is_sporting': 0, 'is_cultural': 0,
            'is_national': 0, 'is_religious': 0,
            'lag_28': np.arange(n_days) % 5, 'sell_price': 1.0 + i,
        }))
    return pd.concat(out, ignore_index=True)


class _Recorder(SSMGlobalBase):
    def _build_network(self):
        raise NotImplementedError

    def _train_loop(self, X, Y, **kw):
        self.X, self.Y = X, Y
        self.sidx, self.fc = kw.get('series_idx'), kw.get('future_cov')


def _fit(seed=0, n_series=3, n_days=200, cov=True, **train):
    cfg = {'forecast': {'horizon': H}, 'train': {'stride': 7, **train},
           'future_covariates': {'enabled': cov},
           'conditioning': {'per_series_affine': True}}
    torch.manual_seed(seed)
    m = _Recorder(cfg)
    m.fit(_frame(n_series, n_days))
    return m


def _windows(m):
    """(series number, window start) of every training window, from the data."""
    idx_to_id = {v: k for k, v in m.series_id_to_idx.items()}
    out = []
    for k in range(len(m.X)):
        uid = idx_to_id[int(m.sidx[k])]
        x_last = float(m.X[k, -1, 0]) * m.scales_[uid]
        i = int(round(x_last)) // 1000
        assert uid == f'FOODS_1_{i:03d}_CA_1_validation'
        t_last = int(round(x_last)) - 1000 * i - 1     # day index of x[-1]
        out.append((i, t_last - SEQ_LEN + 1))
    return out


def _phases_by_series(m):
    """Context-end phases (mod 7) trained per series: e = start + SEQ_LEN."""
    ph = {}
    for i, start in _windows(m):
        ph.setdefault(i, set()).add((start + SEQ_LEN) % P)
    return ph


def _old_grid_reference(frame, stride, scales):
    """The pre-sampling raw-mode loop, re-implemented independently."""
    X, Y, starts = [], [], []
    for uid, g in frame.groupby('id'):
        v = g.sort_values('date')['sales'].to_numpy(np.float32) / scales[uid]
        for i in range(0, len(v) - SEQ_LEN - H + 1, stride):
            y = v[i + SEQ_LEN:i + SEQ_LEN + H]
            if y.sum() > 0:
                X.append(v[i:i + SEQ_LEN]); Y.append(y); starts.append(i)
    return np.array(X, np.float32)[..., None], np.array(Y, np.float32), starts


class TestConfig:
    def test_default_is_grid(self):
        assert _Recorder({'forecast': {'horizon': H}}).sampling == 'grid'

    def test_unknown_mode_is_loud(self):
        with pytest.raises(ValueError, match='train.sampling'):
            _Recorder({'forecast': {'horizon': H}, 'train': {'sampling': 'random'}})


class TestGridUnchanged:
    @pytest.mark.parametrize('stride', [1, 5, 7])
    def test_matches_old_loop(self, stride):
        fr = _frame()
        # zero some targets so the filter is exercised
        fr.loc[(fr['id'] == fr['id'].iloc[0]) & (fr.index % 200 > 120), 'sales'] = 0.0
        m = _Recorder({'forecast': {'horizon': H}, 'train': {'stride': stride}})
        m.fit(fr)
        Xr, Yr, _ = _old_grid_reference(fr.sort_values(['id', 'date']), stride, m.scales_)
        assert np.array_equal(m.X.numpy(), Xr) and np.array_equal(m.Y.numpy(), Yr)

    def test_explicit_grid_equals_default(self):
        a, b = _fit(), _fit(sampling='grid')
        assert torch.equal(a.X, b.X) and torch.equal(a.Y, b.Y)
        assert torch.equal(a.fc, b.fc) and torch.equal(a.sidx, b.sidx)

    def test_feature_mode_grid_unchanged(self):
        """Feature input mode: explicit grid == default, starts on the grid."""
        def fit(**tr):
            cfg = {'forecast': {'horizon': H}, 'train': {'stride': 7, **tr},
                   'conditioning': {'per_series_affine': True}}
            m = _Recorder(cfg)
            m.input_mode, m.feature_cols = 'features', ['lag_28', 'sell_price']
            m.fit(_frame())
            return m
        a, b = fit(), fit(sampling='grid')
        assert torch.equal(a.X, b.X) and torch.equal(a.Y, b.Y)
        assert a.X.shape[-1] == 3
        assert all(s % 7 == 0 for _, s in _windows(a))

    def test_grid_phases_match_trained_phases(self):
        for i, ph in _phases_by_series(_fit()).items():
            assert ph == set(trained_phases(7, P, SEQ_LEN))


class TestRandomOffset:
    def test_each_series_on_its_own_stride_grid(self):
        m = _fit(n_series=30, sampling='random_offset')
        starts = {}
        for i, s in _windows(m):
            starts.setdefault(i, []).append(s)
        for i, ss in starts.items():
            off = ss[0]
            assert 0 <= off < 7
            assert ss == list(range(off, 200 - SEQ_LEN - H + 1, 7))
            # one phase per series, the one trained_phases gives for that offset
            assert {(s + SEQ_LEN) % P for s in ss} == set(
                trained_phases(7, P, SEQ_LEN, start=off))

    def test_counts_within_one_of_grid(self):
        g = _fit(n_series=30)
        r = _fit(n_series=30, sampling='random_offset')
        cg = pd.Series([i for i, _ in _windows(g)]).value_counts()
        cr = pd.Series([i for i, _ in _windows(r)]).value_counts()
        assert ((cg - cr).abs() <= 1).all()

    def test_covers_all_phases_across_series(self):
        ph = _phases_by_series(_fit(n_series=40, sampling='random_offset'))
        assert all(len(p) == 1 for p in ph.values())       # stride 7: one each
        assert set().union(*ph.values()) == set(range(P))  # but all 7 overall


class TestUniform:
    def test_count_equals_grid_per_series(self):
        g, u = _fit(), _fit(sampling='uniform')
        cg = pd.Series([i for i, _ in _windows(g)]).value_counts().sort_index()
        cu = pd.Series([i for i, _ in _windows(u)]).value_counts().sort_index()
        assert cg.equals(cu)

    def test_starts_distinct_in_range_and_cover_all_phases(self):
        # 600 days -> 74 windows per series: every weekday phase is drawn
        # (a miss has probability ~1e-4 per series; the draw is seeded anyway)
        m = _fit(n_days=600, sampling='uniform')
        starts = {}
        for i, s in _windows(m):
            starts.setdefault(i, []).append(s)
        for ss in starts.values():
            assert len(set(ss)) == len(ss) and ss == sorted(ss)
            assert 0 <= min(ss) and max(ss) <= 600 - SEQ_LEN - H
        for ph in _phases_by_series(m).values():
            assert ph == set(range(P)) == set(trained_phases(1, P, SEQ_LEN))

    def test_not_the_grid(self):
        assert any(s % 7 for _, s in _windows(_fit(sampling='uniform')))


@pytest.mark.parametrize('mode', ['random_offset', 'uniform'])
class TestDeterminismAndAlignment:
    def test_deterministic_per_seed(self, mode):
        a, b = _fit(seed=7, n_series=10, sampling=mode), _fit(seed=7, n_series=10, sampling=mode)
        c = _fit(seed=8, n_series=10, sampling=mode)
        assert torch.equal(a.X, b.X) and torch.equal(a.fc, b.fc)
        assert torch.equal(a.sidx, b.sidx)
        assert not torch.equal(a.X, c.X)

    def test_does_not_consume_global_rng(self, mode):
        _fit(seed=3, sampling=mode)
        after_mode = torch.rand(1)
        _fit(seed=3)
        assert torch.equal(after_mode, torch.rand(1))

    @pytest.mark.parametrize('cap', [None, 40])
    def test_alignment_of_x_y_series_and_covariates(self, mode, cap):
        m = _fit(n_series=5, sampling=mode, max_windows=cap)
        if cap:
            assert len(m.X) == len(m.Y) == len(m.sidx) == len(m.fc) == cap
        for k, (i, start) in enumerate(_windows(m)):
            uid = f'FOODS_1_{i:03d}_CA_1_validation'
            y0 = float(m.Y[k, 0]) * m.scales_[uid]
            assert y0 == pytest.approx(1000 * i + start + SEQ_LEN + 1, abs=1e-2)
            tgt = pd.date_range(START + pd.Timedelta(days=start + SEQ_LEN), periods=H)
            assert np.array_equal(m.fc[k].numpy(), m.future_cov_.rows_for(tgt.values))

    def test_zero_target_filter_applies(self, mode):
        fr = _frame(n_series=2)
        fr.loc[fr['id'] == fr['id'].iloc[0], 'sales'] = 0.0   # series 0 silent
        torch.manual_seed(0)
        m = _Recorder({'forecast': {'horizon': H},
                       'train': {'stride': 7, 'sampling': mode},
                       'conditioning': {'per_series_affine': True}})
        m.fit(fr)
        assert {i for i, _ in _windows(m)} == {1}
