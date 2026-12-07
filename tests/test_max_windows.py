"""
train.max_windows: count-matched window subsampling (stride study batch B).

Separates g = gcd(stride, 7) from the number of training windows by uniformly
subsampling the built windows to a fixed count.  Pins down: off by default,
x / y / series_idx / future covariates stay aligned, deterministic per seed.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines.models.ssm_base import SEQ_LEN, SSMGlobalBase

H = 28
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
        }))
    return pd.concat(out, ignore_index=True)


class _Recorder(SSMGlobalBase):
    def _build_network(self):
        raise NotImplementedError

    def _train_loop(self, X, Y, **kw):
        self.X, self.Y = X, Y
        self.sidx, self.fc = kw.get('series_idx'), kw.get('future_cov')


def _fit(seed=0, **train):
    cfg = {'forecast': {'horizon': H}, 'train': {'stride': 1, **train},
           'future_covariates': {'enabled': True},
           'conditioning': {'per_series_affine': True}}
    torch.manual_seed(seed)
    m = _Recorder(cfg)
    m.fit(_frame())
    return m


class TestMaxWindows:
    def test_off_by_default(self):
        m = _fit()
        assert m.max_windows is None
        n = 3 * (200 - SEQ_LEN - H + 1)
        assert m.n_windows_total_ == m.n_windows_ == n == len(m.X)

    def test_cap_above_count_is_a_no_op(self):
        a, b = _fit(), _fit(max_windows=10**9)
        assert torch.equal(a.X, b.X) and torch.equal(a.fc, b.fc)
        assert b.n_windows_ == b.n_windows_total_

    def test_subsamples_to_cap_and_records_counts(self):
        m = _fit(max_windows=50)
        assert len(m.X) == len(m.Y) == len(m.sidx) == len(m.fc) == 50
        assert m.n_windows_ == 50
        assert m.n_windows_total_ == 3 * (200 - SEQ_LEN - H + 1)

    def test_alignment_of_x_y_series_and_covariates(self):
        m = _fit(max_windows=50)
        idx_to_id = {v: k for k, v in m.series_id_to_idx.items()}
        days = []
        for k in range(len(m.X)):
            uid = idx_to_id[int(m.sidx[k])]
            scale = m.scales_[uid]
            y0 = float(m.Y[k, 0]) * scale
            x_last = float(m.X[k, -1, 0]) * scale
            i = int(round(y0)) // 1000
            assert uid == f'FOODS_1_{i:03d}_CA_1_validation'      # series_idx
            assert y0 - x_last == pytest.approx(1.0, abs=1e-2)    # x and y
            t = int(round(y0)) - 1000 * i - 1                      # day index of y[0]
            dow = int(m.fc[k, 0, :7].argmax())                     # covariate weekday
            assert dow == (START + pd.Timedelta(days=t)).dayofweek
            days.append(t)
        assert len(set(days)) > 10    # a spread of windows, not one block

    def test_deterministic_per_seed(self):
        a, b, c = _fit(seed=7, max_windows=50), _fit(seed=7, max_windows=50), \
            _fit(seed=8, max_windows=50)
        assert torch.equal(a.X, b.X) and torch.equal(a.fc, b.fc)
        assert torch.equal(a.sidx, b.sidx)
        assert not torch.equal(a.X, c.X)

    def test_does_not_consume_global_rng(self):
        """Training shuffles/initialises from torch's global RNG; the draw must
        not shift it, or a capped run would also differ in init."""
        _fit(seed=3, max_windows=50)
        after_capped = torch.rand(1)
        _fit(seed=3)
        after_plain = torch.rand(1)
        assert torch.equal(after_capped, after_plain)

    def test_non_positive_cap_rejected(self):
        with pytest.raises(ValueError, match='max_windows'):
            _fit(max_windows=0)
