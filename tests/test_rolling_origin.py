"""Rolling-origin splits (sprint item R3)."""
import numpy as np
import pandas as pd
import pytest

from m5_baselines.data.splits import (
    ORIGINS, rolling_origin_split, split_days,
)

H = 28
MAX_DAY = 1941


def _frame(max_day=MAX_DAY, n_series=2):
    d = np.arange(1, max_day + 1)
    return pd.concat([pd.DataFrame({'id': f's{i}', 'd_int': d, 'sales': 1.0})
                      for i in range(n_series)], ignore_index=True)


class TestDays:
    @pytest.mark.parametrize('origin,first,last', [
        ('O1', 1858, 1885), ('O2', 1886, 1913), ('O3', 1914, 1941),
        ('O4', 1830, 1857), ('O5', 1802, 1829)])
    def test_documented_test_windows(self, origin, first, last):
        s = split_days(MAX_DAY, H, origin)
        assert (s.test_days[0], s.test_days[-1]) == (first, last)
        assert len(s.test_days) == len(s.val_days) == H
        assert s.val_days[-1] + 1 == s.test_days[0]
        assert s.train_end + 1 == s.val_days[0]

    def test_o3_reproduces_historical_split(self):
        """The default must equal the split every existing result used."""
        f = _frame()
        tr, va, te, _ = rolling_origin_split(f, H, 'O3')
        mx = MAX_DAY
        old_test = list(range(mx - H + 1, mx + 1))
        old_val = list(range(mx - 2 * H + 1, mx - H + 1))
        old_train = f[~f['d_int'].isin(old_test + old_val)]
        assert tr.index.equals(old_train.index)
        assert sorted(te['d_int'].unique()) == old_test
        assert sorted(va['d_int'].unique()) == old_val

    def test_unknown_origin_is_loud(self):
        with pytest.raises(ValueError, match='unknown origin'):
            split_days(MAX_DAY, H, 'O9')


class TestNoFutureLeak:
    @pytest.mark.parametrize('origin', sorted(ORIGINS))
    def test_nothing_after_test_window(self, origin):
        tr, va, te, s = rolling_origin_split(_frame(), H, origin)
        assert tr['d_int'].max() < va['d_int'].min()
        assert va['d_int'].max() < te['d_int'].min()
        for part in (tr, va, te):
            assert part['d_int'].max() <= s.test_days[-1]

    def test_disjoint_and_contiguous(self):
        tr, va, te, _ = rolling_origin_split(_frame(), H, 'O1')
        days = np.concatenate([tr['d_int'].unique(), va['d_int'].unique(),
                               te['d_int'].unique()])
        assert len(days) == len(set(days))
        assert days.max() - days.min() + 1 == len(days)
