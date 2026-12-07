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

Rolling origins (H = 24 h)
--------------------------
Same scheme as m5_baselines.data.splits, in hours: test window = one calendar
day, val = the day before, train = strictly before val, nothing after test.
    O1  test 2014-12-29 00:00-23:00   development
    O2  test 2014-12-30 00:00-23:00   development
    O3  test 2014-12-31 00:00-23:00   final, sealed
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

from .splits import DEFAULT_ORIGIN, SplitDays, rolling_origin_split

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
    """SplitDays in hour indices (t) plus the matching timestamps."""
    days: SplitDays
    train_end: pd.Timestamp
    val: tuple
    test: tuple

    @property
    def origin(self) -> str:
        return self.days.origin


def split_electricity(df: pd.DataFrame, origin: str = DEFAULT_ORIGIN,
                      horizon: int = HORIZON):
    """(train, val, test, SplitHours) for one origin; train < val < test, nothing after.

    m5_baselines.data.splits.rolling_origin_split on the integer hour index
    `t`, so the origin arithmetic is literally the M5 one, in hours.
    """
    tr, va, te, d = rolling_origin_split(df, horizon, origin, day_col='t')
    if len(va['t'].unique()) != horizon or len(te['t'].unique()) != horizon:
        raise ValueError('val/test windows are not a full horizon; is the hourly grid complete?')
    ts = lambda part: (pd.Timestamp(part['date'].min()), pd.Timestamp(part['date'].max()))
    sh = SplitHours(d, pd.Timestamp(tr['date'].max()), ts(va), ts(te))
    return tr, va, te, sh
