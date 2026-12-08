"""
NN5 data (stride study, third dataset): the .tsf parser, validation, caching,
the series draw, the long frame and the rolling origins.  Everything runs on
small synthetic .tsf strings / frames; nothing here needs the real download.
"""
import zipfile

import numpy as np
import pandas as pd
import pytest

from m5_baselines.data import nn5 as N
from m5_baselines.data.splits import ORIGINS
from m5_baselines.models.ssm_base import SEQ_LEN

TINY = """# Dataset Information
# A comment line: @data inside a comment is ignored
#
@relation NN5
@attribute series_name string
@attribute start_timestamp date
@frequency daily
@horizon 56
@missing false
@equallength true
@data
T2:1996-03-18 00-00-00:1.5,2,3,4.25
T1:1996-03-18 00-00-00:10,0,30,40
"""


def _tsf(series: dict, start='1996-03-18 00-00-00', freq='daily') -> str:
    head = ['@relation NN5', '@attribute series_name string',
            '@attribute start_timestamp date', f'@frequency {freq}', '@horizon 56',
            '@missing false', '@equallength true', '@data']
    rows = [f'{k}:{start}:' + ','.join(repr(float(v)) for v in vals)
            for k, vals in series.items()]
    return '\n'.join(head + rows) + '\n'


# ── parser ──────────────────────────────────────────────────────────────────
class TestParseTsf:
    def test_tiny_file(self):
        t = N.parse_tsf(TINY)
        assert t.attributes == [('series_name', 'string'), ('start_timestamp', 'date')]
        assert t.frequency == 'daily' and t.horizon == 56
        assert t.missing is False and t.equal_length is True
        assert [r['series_name'] for r in t.series] == ['T2', 'T1']
        assert t.series[0]['start_timestamp'] == pd.Timestamp('1996-03-18')
        np.testing.assert_array_equal(t.series[0]['values'], [1.5, 2, 3, 4.25])

    def test_to_wide_orders_series_numerically(self):
        w = N.tsf_to_wide(N.parse_tsf(TINY))
        assert list(w.columns) == ['T1', 'T2']
        assert w.index[0] == pd.Timestamp('1996-03-18') and len(w) == 4
        assert w.index.freqstr == 'D' and w.index.name == 'date'
        assert w.loc['1996-03-20', 'T1'] == 30 and w.loc['1996-03-21', 'T2'] == 4.25

    def test_numeric_ordering_beyond_nine(self):
        w = N.tsf_to_wide(N.parse_tsf(_tsf({'T10': [1, 2], 'T9': [3, 4], 'T100': [5, 6]})))
        assert list(w.columns) == ['T9', 'T10', 'T100']

    @pytest.mark.parametrize('bad, match', [
        (TINY.replace('1.5,2,3,4.25', '1.5,?,3,4.25'), 'missing'),
        (TINY.replace('1.5,2,3,4.25', '1.5,nan,3,4.25'), 'non-finite'),
        (TINY.replace('1.5,2,3,4.25', '1.5,abc,3,4.25'), 'could not convert'),
        (TINY.replace('T2:1996', 'T2:x:1996'), 'fields'),
        (TINY.replace('@data\n', ''), 'header directive'),
        (TINY.replace('@frequency daily', '@frobnicate daily'), 'unknown directive'),
        (TINY.replace('date\n', 'datetime\n'), 'bad @attribute'),
        (TINY.split('@data')[0], 'no @data'),
    ])
    def test_malformed_input_raises(self, bad, match):
        with pytest.raises(ValueError, match=match):
            N.parse_tsf(bad)

    @pytest.mark.parametrize('text, match', [
        (_tsf({'T1': [1, 2]}, freq='weekly'), 'daily'),
        (_tsf({'X1': [1, 2]}), 'series names'),
        (_tsf({'T1': [1, -2]}), 'negative'),
        (_tsf({'T1': [1, 2], 'T2': [1, 2, 3]}), 'one start/length'),
        (_tsf({'T1': [1, 2]}, start='1996-03-18 12-00-00'), 'midnight'),
    ])
    def test_validation(self, text, match):
        with pytest.raises(ValueError, match=match):
            N.tsf_to_wide(N.parse_tsf(text))

    def test_duplicate_series_rejected(self):
        text = _tsf({'T1': [1, 2]}) + 'T1:1996-03-18 00-00-00:3.0,4.0\n'
        with pytest.raises(ValueError, match='duplicate'):
            N.tsf_to_wide(N.parse_tsf(text))


# ── raw file, cache, draw ───────────────────────────────────────────────────
def _write_zip(raw_dir, text, member=N.TSF_NAME):
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw_dir / N.ZIP_NAME, 'w') as z:
        z.writestr(member, text)


class TestRawAndCache:
    def test_reads_from_zip_and_caches(self, tmp_path):
        _write_zip(tmp_path / 'raw', TINY)
        w = N.daily_wide(tmp_path / 'raw', tmp_path / 'proc', expect_published=False)
        assert (tmp_path / 'proc' / N.CACHE_NAME).exists()
        (tmp_path / 'raw' / N.ZIP_NAME).unlink()          # the cache is used from now on
        w2 = N.daily_wide(tmp_path / 'raw', tmp_path / 'proc')
        pd.testing.assert_frame_equal(w, w2, check_freq=False)

    def test_published_shape_is_enforced(self, tmp_path):
        _write_zip(tmp_path / 'raw', TINY)
        with pytest.raises(ValueError, match='expected'):
            N.daily_wide(tmp_path / 'raw', tmp_path / 'proc')

    def test_reads_the_extracted_tsf_too(self, tmp_path):
        (tmp_path / 'raw').mkdir()
        (tmp_path / 'raw' / N.TSF_NAME).write_text(TINY)
        w = N.daily_wide(tmp_path / 'raw', tmp_path / 'proc', expect_published=False)
        assert w.shape == (4, 2)

    def test_missing_download_is_loud(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='zenodo'):
            N.daily_wide(tmp_path / 'raw', tmp_path / 'proc')

    def test_wrong_member_is_loud(self, tmp_path):
        _write_zip(tmp_path / 'raw', TINY, member='other.tsf')
        with pytest.raises(ValueError, match='no member'):
            N.daily_wide(tmp_path / 'raw', tmp_path / 'proc')


class TestDraw:
    IDS = [f'T{i}' for i in range(1, 112)]

    def test_deterministic_and_prefix(self):
        a = N.choose_series(self.IDS, 5)
        assert a == N.choose_series(self.IDS, 5)
        assert set(a) <= set(N.choose_series(self.IDS, 20))
        assert a != N.choose_series(self.IDS, 5, seed=1)

    @pytest.mark.parametrize('n', [0, -1, 111, 500])
    def test_all(self, n):
        assert N.choose_series(self.IDS, n) == self.IDS


# ── long frame and origins on a full-size synthetic grid ─────────────────────
def _synthetic_wide(n_series=3):
    idx = pd.date_range(N.START, N.END, freq='D', name='date')
    rng = np.random.default_rng(0)
    return pd.DataFrame({f'T{i}': (10 + 2 * i) * (1 + 0.5 * np.sin(2 * np.pi * idx.dayofweek / 7))
                         + rng.uniform(0, 1, len(idx)) for i in range(1, n_series + 1)},
                        index=idx)


@pytest.fixture(scope='module')
def frame():
    return N.to_long(_synthetic_wide())


class TestLongFrame:
    def test_shape_and_columns(self, frame):
        assert list(frame.columns) == ['id', 'date', 'sales', 't', 'dow']
        assert len(frame) == 3 * N.N_DAYS
        assert frame.groupby('id')['t'].agg(['min', 'max']).eq([0, N.N_DAYS - 1]).all().all()
        assert (frame['dow'] == pd.to_datetime(frame['date']).dt.dayofweek).all()

    def test_values_round_trip(self):
        w = _synthetic_wide()
        long = N.to_long(w)
        back = long.pivot(index='date', columns='id', values='sales')
        np.testing.assert_allclose(back[w.columns].to_numpy(), w.to_numpy())

    def test_load_end_to_end(self, tmp_path):
        w = _synthetic_wide(4)
        (tmp_path / 'proc').mkdir()
        w.to_parquet(tmp_path / 'proc' / N.CACHE_NAME)
        long = N.load_nn5(n_series=2, raw_dir=tmp_path / 'raw', processed_dir=tmp_path / 'proc')
        assert long['id'].nunique() == 2
        assert N.load_nn5(raw_dir=tmp_path / 'raw',
                          processed_dir=tmp_path / 'proc')['id'].nunique() == 4


class TestOrigins:
    def test_constants(self):
        assert N.END == pd.Timestamp('1998-05-17') and N.START.day_name() == 'Monday'
        assert N.HORIZON == 28 and N.PERIOD == 7 and N.N_ISSUE_DAYS == 7
        assert N.HORIZON % N.PERIOD == 0 and SEQ_LEN == 2 * N.HORIZON

    @pytest.mark.parametrize('origin, first, last, train_end, n_train', [
        ('O1', '1997-11-03', '1997-12-06', '1997-10-05', 567),
        ('O2', '1998-01-19', '1998-02-21', '1997-12-21', 644),
        ('O3', '1998-02-23', '1998-03-28', '1998-01-25', 679),
    ])
    def test_documented_windows(self, frame, origin, first, last, train_end, n_train):
        tr, va, te, sp = N.split_nn5(frame, origin)
        assert sp.test == (pd.Timestamp(first), pd.Timestamp(last))
        assert sp.train_end == pd.Timestamp(train_end)
        assert tr['date'].nunique() == n_train
        assert va['date'].nunique() == N.HORIZON and te['date'].nunique() == 34
        assert list(sp.issue_times) == list(pd.date_range(first, periods=7, freq='D'))
        assert sp.issue_times[0].day_name() == 'Monday'

    def test_origins_are_disjoint_and_ordered(self):
        assert set(N.ORIGIN_TEST_DAYS) == set(ORIGINS)
        assert N.origin_windows_disjoint()
        d = [pd.Timestamp(N.ORIGIN_TEST_DAYS[o]) for o in ('O1', 'O2', 'O3')]
        assert d == sorted(d)

    def test_no_uk_bank_holiday_in_a_target_window(self):
        holidays = pd.to_datetime(['1997-08-25', '1997-12-25', '1997-12-26', '1998-01-01',
                                   '1998-04-10', '1998-04-13', '1998-05-04'])
        for o in ORIGINS:
            a = pd.Timestamp(N.ORIGIN_TEST_DAYS[o])
            b = a + pd.Timedelta(days=N.eval_days() - 1)
            # a week of margin either side: withdrawals build up before holidays
            assert not ((holidays >= a - pd.Timedelta(days=7))
                        & (holidays <= b + pd.Timedelta(days=7))).any(), o

    @pytest.mark.parametrize('origin', sorted(ORIGINS))
    def test_no_future_leak(self, frame, origin):
        tr, va, te, sp = N.split_nn5(frame, origin)
        assert tr['date'].max() < va['date'].min()
        assert va['date'].max() < te['date'].min() == sp.issue_times[0]
        assert te['date'].max() == sp.test[1]
        assert len(tr) + len(va) + len(te) <= len(frame)   # nothing after the last target

    def test_issue_days_cover_every_weekday(self, frame):
        _, _, te, sp = N.split_nn5(frame, 'O1')
        t0 = int(te.loc[te['date'] == sp.issue_times[0], 't'].iloc[0])
        assert sorted((t0 + d) % N.PERIOD for d in range(N.N_ISSUE_DAYS)) == list(range(7))
        assert sorted(d.dayofweek for d in sp.issue_times) == list(range(7))

    def test_last_target_day_must_exist(self, frame):
        short = frame[pd.to_datetime(frame['date']) < pd.Timestamp('1998-03-20')]
        with pytest.raises(ValueError, match='before the last target day'):
            N.split_nn5(short, 'O3')

    def test_incomplete_grid_raises(self, frame):
        hole = frame[~((frame['id'] == 'T2') & (frame['date'] == pd.Timestamp('1997-11-10')))]
        with pytest.raises(ValueError, match='not complete'):
            N.split_nn5(hole, 'O1')

    def test_unknown_origin(self, frame):
        with pytest.raises(ValueError, match='unknown origin'):
            N.split_nn5(frame, 'O9')

    def test_windows_per_series(self):
        assert N.windows_per_series(567, 7) == 70
        assert N.windows_per_series(567, 14) == 35
        assert N.windows_per_series(80, 7) == 0
