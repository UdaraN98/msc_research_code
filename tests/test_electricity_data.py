"""
Electricity data (stride study, second dataset): parsing, hourly aggregation,
client selection, caching, the deterministic client draw, and the rolling
origins.  Everything runs on small synthetic files in the UCI format; nothing
here needs the real download.
"""
import zipfile

import numpy as np
import pandas as pd
import pytest

from m5_baselines.data import electricity as E
from m5_baselines.data.splits import ORIGINS

RAW_START = pd.Timestamp('2011-12-31 00:15')
RAW_END = pd.Timestamp('2012-01-03 00:00')
WIN_START = pd.Timestamp('2012-01-01 00:00')
WIN_END = pd.Timestamp('2012-01-02 23:00')


def _raw_frame():
    """15-min wide frame: MT_001/004 healthy, MT_002 starts late, MT_003 dies,
    MT_005 is zero through 2011 and starts exactly at the window start (kept:
    the 2012 window has no leading zeros)."""
    idx = pd.date_range(RAW_START, RAW_END, freq='15min')
    n = len(idx)
    rng = np.random.default_rng(0)
    w = pd.DataFrame({c: np.round(rng.uniform(1, 10, n), 4)
                      for c in ('MT_001', 'MT_002', 'MT_003', 'MT_004', 'MT_005')},
                     index=idx)
    w.loc[idx < pd.Timestamp('2012-01-02 05:00'), 'MT_002'] = 0.0   # leading zeros into the window
    w.loc[idx >= pd.Timestamp('2012-01-02 00:15'), 'MT_003'] = 0.0  # dead on the last day
    w.loc[idx <= pd.Timestamp('2012-01-01 00:00'), 'MT_005'] = 0.0  # first hour = 2012-01-01 00:00
    return w


def _to_uci_text(w: pd.DataFrame) -> str:
    """The published layout: quoted header/timestamps, ';' separators, ',' decimals."""
    lines = ['"";' + ';'.join(f'"{c}"' for c in w.columns)]
    for ts, row in w.iterrows():
        vals = ';'.join(('0' if v == 0 else repr(float(v)).replace('.', ',')) for v in row)
        lines.append(f'"{ts:%Y-%m-%d %H:%M:%S}";{vals}')
    return '\n'.join(lines) + '\n'


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / 'raw'
    d.mkdir()
    with zipfile.ZipFile(d / E.ZIP_NAME, 'w') as z:
        z.writestr(E.TXT_NAME, _to_uci_text(_raw_frame()))
    return d


class TestParse:
    def test_reads_semicolons_and_comma_decimals(self, raw_dir):
        w = E.parse_raw(E._open_raw(raw_dir))
        ref = _raw_frame()
        assert list(w.columns) == list(ref.columns)
        assert w.index.equals(ref.index)
        np.testing.assert_allclose(w.to_numpy(), ref.to_numpy(), rtol=0, atol=1e-9)

    def test_rejects_unexpected_columns(self, tmp_path):
        p = tmp_path / 'bad.txt'
        p.write_text('"";"MT_001";"bogus"\n"2012-01-01 00:15:00";1,0;2,0\n')
        with pytest.raises(ValueError, match='unexpected columns'):
            E.parse_raw(open(p, 'rb'))

    def test_rejects_negative_readings(self, tmp_path):
        p = tmp_path / 'neg.txt'
        p.write_text('"";"MT_001"\n"2012-01-01 00:15:00";-1,0\n')
        with pytest.raises(ValueError, match='negative'):
            E.parse_raw(open(p, 'rb'))

    def test_missing_download_is_loud(self, tmp_path):
        with pytest.raises(FileNotFoundError, match='UCI'):
            E._open_raw(tmp_path)


class TestHourly:
    def test_hour_h_sums_the_four_readings_ending_in_it(self):
        ref = _raw_frame()
        h = E.to_hourly(ref)
        # hour 2012-01-01 03:00 = readings stamped 03:15, 03:30, 03:45, 04:00
        stamps = pd.to_datetime(['2012-01-01 03:15', '2012-01-01 03:30',
                                 '2012-01-01 03:45', '2012-01-01 04:00'])
        assert h.loc['2012-01-01 03:00', 'MT_001'] == pytest.approx(
            ref.loc[stamps, 'MT_001'].sum())
        assert h.index[0] == pd.Timestamp('2011-12-31 00:00')
        assert h.index[-1] == pd.Timestamp('2012-01-02 23:00')
        assert np.allclose(h.sum().to_numpy(), ref.sum().to_numpy())   # nothing lost

    def test_partial_hour_raises(self):
        ref = _raw_frame().iloc[:-1]       # last hour now has 3 readings
        with pytest.raises(ValueError, match='exactly four'):
            E.to_hourly(ref)

    def test_select_drops_late_starters_and_dead_clients(self):
        h = E.select_clients(E.to_hourly(_raw_frame()), WIN_START, WIN_END)
        assert list(h.columns) == ['MT_001', 'MT_004', 'MT_005']
        assert h.index[0] == WIN_START and h.index[-1] == WIN_END
        assert len(h) == 48

    @pytest.mark.parametrize('zero_days,kept', [(E.MAX_ZERO_DAYS, True),
                                                (E.MAX_ZERO_DAYS + 1, False)])
    def test_dead_meter_stretch(self, zero_days, kept):
        idx = pd.date_range('2011-12-31', '2012-01-30 23:00', freq='h')
        h = pd.DataFrame({'MT_001': 1.0, 'MT_002': 1.0}, index=idx)
        h.loc[(idx >= '2012-01-10') & (idx < pd.Timestamp('2012-01-10')
                                       + pd.Timedelta(days=zero_days)), 'MT_002'] = 0.0
        out = E.select_clients(h, pd.Timestamp('2012-01-01'), pd.Timestamp('2012-01-30 23:00'))
        assert ('MT_002' in out.columns) is kept and 'MT_001' in out.columns


class TestCache:
    def test_cache_round_trip_and_is_used(self, raw_dir, tmp_path):
        proc = tmp_path / 'proc'
        a = E.hourly_wide(raw_dir, proc, start=WIN_START, end=WIN_END)
        assert (proc / E.CACHE_NAME).exists()
        (raw_dir / E.ZIP_NAME).unlink()   # second call must not need the raw file
        b = E.hourly_wide(raw_dir, proc, start=WIN_START, end=WIN_END)
        pd.testing.assert_frame_equal(a, b, check_freq=False)

    def test_reads_the_extracted_txt_too(self, tmp_path):
        d = tmp_path / 'raw'
        d.mkdir()
        (d / E.TXT_NAME).write_text(_to_uci_text(_raw_frame()))
        w = E.hourly_wide(d, tmp_path / 'proc', start=WIN_START, end=WIN_END)
        assert list(w.columns) == ['MT_001', 'MT_004', 'MT_005']


class TestClientDraw:
    POOL = [f'MT_{i:03d}' for i in range(1, 321)]

    def test_deterministic(self):
        assert E.choose_clients(self.POOL, 100) == E.choose_clients(self.POOL[::-1], 100)

    def test_seed_matters(self):
        assert E.choose_clients(self.POOL, 100, seed=1) != E.choose_clients(self.POOL, 100, seed=2)

    def test_smaller_draw_is_a_subset(self):
        """Smoke-test clients are among the full run's clients."""
        assert set(E.choose_clients(self.POOL, 5)) <= set(E.choose_clients(self.POOL, 100))

    @pytest.mark.parametrize('n', [0, 320, 1000])
    def test_all(self, n):
        assert E.choose_clients(self.POOL, n) == self.POOL


def _grid_wide(n_clients=3, start=E.START, end=E.END):
    idx = pd.date_range(start, end, freq='h')
    rng = np.random.default_rng(1)
    return pd.DataFrame({f'MT_{i:03d}': rng.uniform(1, 5, len(idx))
                         for i in range(1, n_clients + 1)}, index=idx)


class TestLong:
    def test_shape_and_columns(self):
        w = _grid_wide()
        f = E.to_long(w)
        assert len(f) == 3 * 26304          # 2012-2014, every hour
        assert list(f.columns) == ['id', 'date', 'sales', 't', 'hour', 'dow']
        s = f[f['id'] == 'MT_002'].sort_values('date')
        np.testing.assert_allclose(s['sales'].to_numpy(), w['MT_002'].to_numpy())
        assert s['t'].tolist() == list(range(26304))
        assert (s['hour'].to_numpy() == s['date'].dt.hour.to_numpy()).all()
        assert (s['dow'].to_numpy() == s['date'].dt.dayofweek.to_numpy()).all()

    def test_load_electricity_end_to_end(self, raw_dir, tmp_path, monkeypatch):
        proc = tmp_path / 'proc'
        E.hourly_wide(raw_dir, proc, start=WIN_START, end=WIN_END)   # prime cache
        f1 = E.load_electricity(n_clients=1, raw_dir=raw_dir, processed_dir=proc)
        f2 = E.load_electricity(n_clients=1, raw_dir=raw_dir, processed_dir=proc)
        pd.testing.assert_frame_equal(f1, f2)
        assert f1['id'].nunique() == 1 and len(f1) == 48


@pytest.fixture(scope='module')
def frame():
    return E.to_long(_grid_wide(n_clients=2))


class TestOrigins:
    HOUR = pd.Timedelta(hours=1)

    @pytest.mark.parametrize('origin,test_day', [
        ('O1', '2014-11-18'), ('O2', '2014-11-25'), ('O3', '2014-12-02')])
    def test_documented_windows(self, frame, origin, test_day):
        tr, va, te, sp = E.split_electricity(frame, origin)
        day = pd.Timestamp(test_day)
        assert sp.test_day == (day, day + 23 * self.HOUR)
        assert sp.test == (day, day + 46 * self.HOUR)          # 47 h of targets
        assert sp.val == (day - 24 * self.HOUR, day - self.HOUR)
        assert sp.train_end == day - 25 * self.HOUR
        assert sp.origin == origin
        assert list(sp.issue_times) == list(pd.date_range(day, periods=24, freq='h'))
        assert va.groupby('id').size().eq(24).all()
        assert te.groupby('id').size().eq(47).all()

    def test_origins_are_weekly_tuesdays_away_from_holidays(self):
        days = [pd.Timestamp(E.ORIGIN_TEST_DAYS[o]) for o in ('O1', 'O2', 'O3')]
        assert all(d.day_name() == 'Tuesday' for d in days)
        assert all(b - a == pd.Timedelta(days=7) for a, b in zip(days, days[1:]))
        # Portuguese public holidays observed in 2014 (Nov 1 and Dec 1 were
        # suspended 2013-2015), plus the Christmas period.
        holidays = pd.to_datetime(['2014-12-08', '2014-12-24', '2014-12-25',
                                   '2014-12-26', '2014-12-31'])
        for d in days:
            span = pd.date_range(d - pd.Timedelta(days=3), d + pd.Timedelta(days=2))
            assert not span.isin(holidays).any()

    def test_last_target_hour_must_exist(self, frame):
        short = frame[frame['date'] <= pd.Timestamp('2014-11-19 21:00')]
        with pytest.raises(ValueError, match='last target hour'):
            E.split_electricity(short, 'O1')

    @pytest.mark.parametrize('origin', sorted(ORIGINS))
    def test_no_future_leak(self, frame, origin):
        tr, va, te, sp = E.split_electricity(frame, origin)
        assert tr['date'].max() < va['date'].min()
        assert va['date'].max() < te['date'].min() == sp.test_day[0]
        for part in (tr, va, te):
            assert part['date'].max() <= sp.test[1]
        assert tr['date'].min() == E.START

    def test_issue_hours_cover_every_phase(self, frame):
        """Issue hours span all 24 hours of the day (not just midnight)."""
        for o in ORIGINS:
            _, _, te, sp = E.split_electricity(frame, o)
            assert te['date'].min().hour == 0
            assert sorted(sp.issue_times.hour) == list(range(24))

    def test_split_is_deterministic(self, frame):
        a = E.split_electricity(frame, 'O1')
        b = E.split_electricity(frame, 'O1')
        for x, y in zip(a[:3], b[:3]):
            pd.testing.assert_frame_equal(x, y)

    @pytest.mark.parametrize('hole', ['2014-11-17 05:00', '2014-11-19 20:00'])
    def test_incomplete_grid_raises(self, frame, hole):
        broken = frame[~((frame['date'] == pd.Timestamp(hole)) & (frame['id'] == 'MT_001'))]
        with pytest.raises(ValueError, match='full horizon'):
            E.split_electricity(broken, 'O1')

    def test_unknown_origin(self, frame):
        with pytest.raises(ValueError, match='unknown origin'):
            E.split_electricity(frame, 'O9')
