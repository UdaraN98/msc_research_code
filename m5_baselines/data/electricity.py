"""
UCI ElectricityLoadDiagrams20112014 — the hourly second dataset of the stride study.

Why this exists
---------------
The stride-aliasing result was shown on M5 (daily, P = 7).  A second dataset
with a different period checks that it is about gcd(stride, P) and not about
weekly retail data: hourly electricity load has P = 24, and stride 24 ("one
window per day") is the natural choice that phase-locks it.

Source
------
https://archive.ics.uci.edu/dataset/321 — 370 clients (MT_001..MT_370), one
reading every 15 minutes from 2011-01-01 00:15 to 2015-01-01 00:00, in kW
averaged over the 15 minutes.  ';'-separated, ',' decimals.  The download is
untrusted data: it is parsed with pandas.read_csv and nothing else, straight
out of the zip (never extracted, never executed).

Preprocessing (deterministic)
-----------------------------
1. Hourly sums.  A reading stamped hh:15 covers hh:00-hh:15, so readings are
   shifted back 15 minutes and summed per hour: hour hh holds the readings
   stamped hh:15, hh:30, hh:45 and (hh+1):00, and every hour has exactly four.
   The sum is in "kW x 15 min" units (= 4 x kWh); every metric used here is
   scale-free, so the unit does not matter.
2. Every series starts on 2012-01-01 00:00 and ends 2014-12-31 23:00 (26,304
   hours).  Clients join at different times with leading zeros (160 of the
   370 start exactly at 2012-01-01 00:00, ~50 later).  A client is kept only
   if it has a non-zero reading on 2012-01-01 or earlier (so its series has
   no leading-zero stretch), a non-zero reading on the final day (so the test
   windows are not dead air), and at most MAX_ZERO_DAYS all-zero calendar
   days in the window (drops dead-meter stretches, e.g. MT_132's 108 days).
   On the real file this keeps 315 of 370 clients.
3. N clients (default 100) are drawn from the kept ones with a FIXED data seed
   (CLIENT_SEED), independent of the training seed: every training seed sees the
   same clients.  The draw is a seeded permutation, so the N-client set is a
   prefix of the (N+k)-client set — smoke-test clients are a subset of the full
   run's.
4. Time stamps are the local Portuguese clock as published: the March DST hour
   is all zeros and the October one holds two hours.  We keep the regular grid
   (24 rows every day), which is what the calendar covariates key on.

The hourly wide frame of all kept clients is cached at
data/processed/electricity_hourly_v2.parquet (git-ignored); the client draw
and the long frame are rebuilt from it on every load.

Rolling origins (H = 24 h, issued from every hour of the test day)
------------------------------------------------------------------
Each origin names a TEST DAY.  A 24-hour-ahead forecast is issued from every
hour h = 0..23 of it: issue time tau_h = test_start + h, context = the actuals
before tau_h (train + val + the test-day hours already observed at tau_h),
target = [tau_h, tau_h + 24).  Evaluating at every origin, as Saleem et al.
(2026) do, is what exposes PARTIAL aliasing: a stride with g = gcd(s, 24) < 24
trains 24/g of the phases, and only issue hours on an untrained phase rotate.
With a single midnight issue time per day that was invisible (hour 0 happens
to be a trained phase for s8, s25 and s23).

So the actuals window ("test") spans N_ISSUE_HOURS - 1 + H = 47 hours,
test_start .. test_start + 46 h.  val = the 24 hours before test_start (the
day before), train = strictly before val, and rows after the last target hour
are dropped.  The model is trained once per origin on train (+ val for early
stopping / scales); only inference is repeated per issue hour.

    O1  test day Tue 2014-11-18  (actuals to Wed 11-19 22:00)   development
    O2  test day Tue 2014-11-25  (actuals to Wed 11-26 22:00)   development
    O3  test day Tue 2014-12-02  (actuals to Wed 12-03 22:00)   final, sealed
    O4  test day Tue 2014-11-11  (actuals to Wed 11-12 22:00)   additional
    O5  test day Tue 2014-11-04  (actuals to Wed 11-05 22:00)   additional

Why these days: one week apart and on the same weekday, so the three origins
differ by season drift only, not by weekday mix; all in the ordinary
mid-November / early-December stretch, away from the Christmas/New-Year
period (the old origins, Dec 29-31, sat in a holiday week, next to the
Dec 25 collapse to ~60 % of normal load) and from the October DST change
(2014-10-26).  Portuguese public holidays in 2014: Jan 1, Apr 18 (Good
Friday), Apr 20 (Easter), Apr 25, May 1, Jun 10, Aug 15, Dec 8, Dec 25.  Four
holidays were suspended 2013-2015 (Law 23/2012; restored by Law 8/2016):
Corpus Christi, Oct 5, Nov 1 and Dec 1 -- so Mon 2014-12-01, O3's val day,
was an ordinary working day (and the 100-client daily total shows no dip on
it).  Nearest holiday after O3's window: Mon 2014-12-08.  Every context,
val day and 47-hour target window above is a regular working week.

Origins are evaluated independently: each is an expanding-window split, so a
later origin's training set includes an earlier origin's test window (e.g.
O2 trains on Nov 18-19).  That is the usual rolling-origin design and leaks
nothing: no origin ever sees data at or after its own test_start in training,
and inference contexts only ever see hours before their issue time.
"""
from __future__ import annotations

import logging
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .splits import DEFAULT_ORIGIN, ORIGINS

logger = logging.getLogger(__name__)

ZIP_NAME = 'electricityloaddiagrams20112014.zip'
TXT_NAME = 'LD2011_2014.txt'
CACHE_NAME = 'electricity_hourly_v2.parquet'   # bump when the selection changes
MAX_ZERO_DAYS = 7        # dead-meter filter: at most a week of all-zero days
RAW_DIR = 'data/raw/electricity'
PROCESSED_DIR = 'data/processed'

START = pd.Timestamp('2012-01-01 00:00')
END = pd.Timestamp('2014-12-31 23:00')
PERIOD = 24              # daily seasonality in hours
HORIZON = 24             # one day ahead
CLIENT_SEED = 20112014   # fixed DATA seed: which clients, not training randomness
DEFAULT_N_CLIENTS = 100
# Rolling origins: test day per origin (issue hours 00:00..23:00 of that day).
# See the module docstring for the choice and the holiday check.
ORIGIN_TEST_DAYS = {'O1': '2014-11-18', 'O2': '2014-11-25', 'O3': '2014-12-02',
                    'O4': '2014-11-11', 'O5': '2014-11-04'}
N_ISSUE_HOURS = PERIOD   # one forecast from every hour of the test day
assert set(ORIGIN_TEST_DAYS) == set(ORIGINS)   # same names as the M5 origins (CLI choices)

_CLIENT_RE = re.compile(r'^MT_\d{3}$')


# ── raw → hourly wide ───────────────────────────────────────────────────────
def _open_raw(raw_dir: Path):
    """File handle on the raw text, from the extracted .txt or from the zip."""
    txt = raw_dir / TXT_NAME
    if txt.exists():
        return open(txt, 'rb')
    z = raw_dir / ZIP_NAME
    if not z.exists():
        raise FileNotFoundError(
            f'neither {txt} nor {z} exists. Download the UCI zip into {raw_dir}: '
            'https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip')
    zf = zipfile.ZipFile(z)
    if TXT_NAME not in zf.namelist():
        raise ValueError(f'{z} has no member {TXT_NAME} (members: {zf.namelist()[:5]})')
    return zf.open(TXT_NAME)


def parse_raw(fh) -> pd.DataFrame:
    """15-minute wide frame (timestamp index x MT_xxx columns), validated.

    Plain pandas parsing of untrusted text: anything not shaped like the
    published file raises rather than being coerced.
    """
    wide = pd.read_csv(fh, sep=';', decimal=',', index_col=0, low_memory=False)
    wide.index = pd.to_datetime(wide.index, format='%Y-%m-%d %H:%M:%S')
    bad = [c for c in wide.columns if not _CLIENT_RE.match(str(c))]
    if bad:
        raise ValueError(f'unexpected columns in raw file: {bad[:5]}')
    wide = wide.astype(np.float64)
    if not np.isfinite(wide.to_numpy()).all() or (wide.to_numpy() < 0).any():
        raise ValueError('raw file has non-finite or negative readings')
    return wide


def to_hourly(wide15: pd.DataFrame) -> pd.DataFrame:
    """Sum 15-minute readings into hours labelled by their start (see module doc)."""
    hour = (wide15.index - pd.Timedelta(minutes=15)).floor('h')
    g = wide15.groupby(hour)
    counts = g.size()
    if (counts != 4).any():
        raise ValueError(f'{int((counts != 4).sum())} hours do not have exactly four '
                         '15-minute readings')
    out = g.sum()
    out.index.name = 'date'
    return out


def select_clients(hourly: pd.DataFrame, start=START, end=END) -> pd.DataFrame:
    """Clip to [start, end] and keep clients active before start and on the last day."""
    nz = hourly.to_numpy() > 0
    idx = pd.DatetimeIndex(hourly.index)
    has_any = nz.any(axis=0)
    first_pos = np.argmax(nz, axis=0)                      # first non-zero row
    last_pos = len(idx) - 1 - np.argmax(nz[::-1], axis=0)  # last non-zero row
    first_day_end = pd.Timestamp(start) + pd.Timedelta(days=1)
    last_day = pd.Timestamp(end).normalize()
    in_win = (idx >= start) & (idx <= end)
    win = hourly.loc[in_win]
    zero_days = (win.groupby(win.index.normalize()).sum() == 0).sum().to_numpy()
    keep = (has_any
            & (first_pos < idx.searchsorted(first_day_end))
            & (last_pos >= idx.searchsorted(last_day))
            & (zero_days <= MAX_ZERO_DAYS))
    clipped = win.loc[:, hourly.columns[keep]]
    expected = pd.date_range(start, end, freq='h')
    if not clipped.index.equals(expected):
        raise ValueError('hourly grid has gaps between START and END')
    logger.info(f'Electricity: kept {int(keep.sum())} of {hourly.shape[1]} clients '
                f'(non-zero on {pd.Timestamp(start).date()} and on {last_day.date()}, '
                f'<= {MAX_ZERO_DAYS} all-zero days)')
    return clipped


def hourly_wide(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, rebuild: bool = False,
                start=START, end=END) -> pd.DataFrame:
    """Hourly load of every kept client, [start, end]; cached as parquet.

    The cache name does not encode start/end: those are parameters for tests
    on small synthetic files (in their own temp dirs), not knobs for real runs.
    """
    cache = Path(processed_dir) / CACHE_NAME
    if cache.exists() and not rebuild:
        w = pd.read_parquet(cache)
        w.index = pd.DatetimeIndex(w.index, name='date')
        return w
    logger.info(f'Electricity: parsing raw file under {raw_dir} (one-off, ~1 min) …')
    with _open_raw(Path(raw_dir)) as fh:
        wide15 = parse_raw(fh)
    w = select_clients(to_hourly(wide15), start, end)
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Per-process temp name + atomic rename: two batches (different MODELs)
    # sharing one frozen worktree may both build the cache on their first run;
    # each writes a complete file and the last rename wins with identical data.
    # (Ends in .parquet so a crash leftover is git-ignored, not a dirty tree.)
    tmp = cache.with_name(f'{cache.stem}.{os.getpid()}.tmp.parquet')
    w.to_parquet(tmp)
    tmp.replace(cache)
    logger.info(f'Electricity: cached {w.shape} → {cache}')
    return w


# ── client draw and long frame ──────────────────────────────────────────────
def choose_clients(clients, n: int, seed: int = CLIENT_SEED) -> list[str]:
    """Deterministic draw of n clients; n <= 0 or n >= len -> all.

    Seeded permutation of the sorted ids, so the n-set is a prefix of any
    larger draw with the same seed.
    """
    pool = sorted(clients)
    if n <= 0 or n >= len(pool):
        return pool
    perm = np.random.default_rng(seed).permutation(len(pool))
    return sorted(pool[i] for i in perm[:n])


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Long frame: id, date, sales, t (hours since the first row), hour, dow."""
    ts = pd.DatetimeIndex(wide.index)
    n_t, n_c = len(ts), wide.shape[1]
    t = ((ts - ts[0]) // pd.Timedelta(hours=1)).to_numpy().astype(np.int64)
    return pd.DataFrame({
        'id': np.repeat(np.asarray(wide.columns, dtype=object), n_t),
        'date': np.tile(ts.to_numpy(), n_c),
        'sales': wide.to_numpy().T.reshape(-1).astype(np.float64),
        't': np.tile(t, n_c),
        'hour': np.tile(ts.hour.to_numpy(), n_c).astype(np.int8),
        'dow': np.tile(ts.dayofweek.to_numpy(), n_c).astype(np.int8),
    })


def load_electricity(n_clients: int = DEFAULT_N_CLIENTS, client_seed: int = CLIENT_SEED,
                     raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR,
                     rebuild: bool = False) -> pd.DataFrame:
    """Long hourly frame for n_clients deterministically drawn clients."""
    w = hourly_wide(raw_dir, processed_dir, rebuild=rebuild)
    keep = choose_clients(w.columns, n_clients, client_seed)
    return to_long(w[keep])


# ── rolling origins ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SplitHours:
    """Timestamps of one origin's split.

    val, test_day and test are inclusive (first, last) hour pairs; test is the
    actuals window the issue-hour forecasts are scored on (47 hours).
    """
    origin: str
    train_end: pd.Timestamp
    val: tuple
    test_day: tuple
    test: tuple

    @property
    def issue_times(self) -> pd.DatetimeIndex:
        """Forecast issue times: every hour of the test day."""
        return pd.date_range(self.test_day[0], self.test_day[1], freq='h')


def eval_hours(horizon: int = HORIZON, n_issue: int = N_ISSUE_HOURS) -> int:
    """Hours of actuals needed after test_start: n_issue - 1 + horizon (47)."""
    return n_issue - 1 + horizon


def split_electricity(df: pd.DataFrame, origin: str = DEFAULT_ORIGIN,
                      horizon: int = HORIZON, n_issue: int = N_ISSUE_HOURS):
    """(train, val, test, SplitHours) for one origin; train < val < test, nothing after.

    test_start = ORIGIN_TEST_DAYS[origin] 00:00.  val = [test_start - horizon,
    test_start), train = everything before val, test = the n_issue - 1 + horizon
    hours from test_start (targets of every issue hour).  Raises unless every
    client has a complete val and test window.
    """
    if origin not in ORIGIN_TEST_DAYS:
        raise ValueError(f'unknown origin {origin!r}; expected one of {sorted(ORIGIN_TEST_DAYS)}')
    hour = pd.Timedelta(hours=1)
    test_start = pd.Timestamp(ORIGIN_TEST_DAYS[origin])
    n_eval = eval_hours(horizon, n_issue)
    test_last = test_start + (n_eval - 1) * hour
    val_start = test_start - horizon * hour
    dates = pd.to_datetime(df['date'])
    if dates.max() < test_last:
        raise ValueError(f'origin {origin}: data end {dates.max()} is before the last '
                         f'target hour {test_last} ({n_eval} h after {test_start})')
    tr = df[dates < val_start].copy()
    va = df[(dates >= val_start) & (dates < test_start)].copy()
    te = df[(dates >= test_start) & (dates <= test_last)].copy()
    n_ids = df['id'].nunique()
    if (va.groupby('id').size().reindex(df['id'].unique()).ne(horizon).any()
            or te.groupby('id').size().reindex(df['id'].unique()).ne(n_eval).any()
            or va['id'].nunique() != n_ids or te['id'].nunique() != n_ids):
        raise ValueError('val/test windows are not a full horizon for every client; '
                         'is the hourly grid complete?')
    sh = SplitHours(origin=origin,
                    train_end=pd.Timestamp(tr['date'].max()),
                    val=(val_start, test_start - hour),
                    test_day=(test_start, test_start + (n_issue - 1) * hour),
                    test=(test_start, test_last))
    return tr, va, te, sh
