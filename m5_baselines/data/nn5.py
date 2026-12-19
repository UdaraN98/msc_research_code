"""
NN5 daily ATM cash withdrawals — the third dataset of the stride study.

Why this exists
---------------
Stride aliasing was shown on M5 (daily retail, P = 7) and UCI electricity
(hourly load, P = 24).  NN5 puts it in a third domain, banking: 111 UK ATMs,
daily cash withdrawals with a strong weekly cycle (P = 7), the dataset Ben
Taieb et al. (2012) used to compare multi-step forecasting strategies.

Source
------
Monash Time Series Forecasting Repository, "NN5 Daily Dataset (without
Missing Values)", Zenodo record 4656117 (doi:10.5281/zenodo.4656117, CC BY
4.0):

    https://zenodo.org/records/4656117
    nn5_daily_dataset_without_missing_values.zip   289,779 bytes
    md5     b208d822caac412a881b52452467a0bb
    sha256  14d504384a97f7730a4b2595da9f35f77ee82b1974ffcf515eb17d607f7a07bb

The zip holds one .tsf file (Monash's text format).  Monash replaced each
missing value of the competition data by the median of the same weekday over
the whole series.  The download is untrusted data: the .tsf text is read
straight out of the zip (never extracted) and parsed by parse_tsf() below,
which only splits strings and converts numbers; anything not shaped like the
published file raises.

Series: T1..T111, every one starting 1996-03-18 (a Monday) with 791 daily
values, so all end on 1998-05-17 (a Sunday) and share one daily grid.  The
Monash file holds the 735 days the NN5 competition published for training
(to 1998-03-22) AND the 56-day competition test period (1998-03-23 ..
1998-05-17).  419 of the 87,801 values (0.5 %) are exact zeros, scattered
over 95 series and mostly on Saturdays (ATM out of service / no
withdrawals); they are kept as published.

The wide frame (date x series) is cached at data/processed/nn5_daily_v1.parquet
(git-ignored) and the long frame is rebuilt from it on every load.

Rolling origins (H = 28 days, issued from every day of a test week)
-------------------------------------------------------------------
Horizon H = 28, the M5 horizon, rather than 14:
  * SEQ_LEN stays 56 = 2 H, the same context/horizon ratio as M5, so the
    networks are configured exactly as on M5 and only the data changes;
  * 28 = 4 P, so every forecast covers whole weeks and the phase fingerprint
    sees four full cycles;
  * the series are short (791 days) but 28 still leaves 567-679 training days
    per origin (70-86 stride-7 windows per series, x 111 series).  H = 14
    would add only a few windows and make NN5 the odd one out.
(NN5 competition forecasts were 56 days ahead; 56 would make every origin's
target window 62 days long, so three disjoint, holiday-free windows no
longer fit in the data.)

Each origin names a TEST WEEK, Monday..Sunday.  A 28-day forecast is issued
from every day d = 0..6 of it: issue time tau_d = test_start + d days, context
= actuals before tau_d, target = [tau_d, tau_d + 28).  Issuing from all seven
weekdays evaluates all seven weekly phases, as the 24 issue hours do for
electricity: a stride with g = gcd(s, 7) = 7 trains one weekday phase, and
only issue days on the other six are rotated.

So the actuals window ("test") is N_ISSUE_DAYS - 1 + H = 34 days.  val = the
28 days before test_start, train = strictly before val, and rows after the
last target day are dropped.

    O1  test week Mon 1997-11-03  (actuals to Sat 1997-12-06)   development
    O2  test week Mon 1998-01-19  (actuals to Sat 1998-02-21)   development
    O3  test week Mon 1998-02-23  (actuals to Sat 1998-03-28)   final, sealed
    O4  test week Mon 1997-09-29  (actuals to Sat 1997-11-01)   additional
    O5  test week Mon 1997-07-14  (actuals to Sat 1997-08-16)   additional

O4 and O5 were added on 17 Dec (external review) by the rule used for the
others, going backwards: O4 is the latest Monday whose window ends before O1's
starts; O5 is the latest Monday whose window ends a clear week before the 25
August bank holiday (the windows in between contain it).

Why these weeks: none of the 34-day target windows overlap (the
origins are independent tests, as M5's are) and none touches a UK bank
holiday or the days around one, where the weekly shape breaks: withdrawals
spike on days that are usually quiet (Mon-Tue 22-23 Dec 1997 at 1.9-2.3x the
median day, Wed 8 Apr and Thu 30 Apr 1998 at ~1.8-2x, against ~0.8x for a
usual Monday/Tuesday) and then collapse.  UK bank holidays in range: 25-26 Dec 1997, 1 Jan 1998,
10 and 13 Apr 1998 (Easter), 4 May 1998.  So:
  * O3 ends a week before the pre-Easter build-up (from Wed 1998-04-08);
  * O2 is the latest Monday whose window ends before O3's starts; it begins
    after the January lull that follows New Year (weekly totals ~0.89 of
    the median through mid-January);
  * O1 ends before the pre-Christmas build-up (weekly totals 1.18 and 1.43
    of the median in the weeks to 14 and 21 December).
The competition's own test period (from 1998-03-23) is only partly used (O3's
last six days); it holds both Easter and the May bank holiday.
O2's val window (1997-12-22..1998-01-18) does contain Christmas: val is only
the held-out loss curve (no early stopping), so this changes no forecast.

Training data per origin: O1 1996-03-18..1997-10-05 (567 days), O2
..1997-12-21 (644 days), O3 ..1998-01-25 (679 days), O4 ..1997-08-31 (532
days), O5 ..1997-06-15 (455 days).  Each origin is an
expanding-window split: a later origin's training set includes an earlier
origin's test window.  That leaks nothing: no origin ever trains on data at
or after its own val start, and inference contexts only see days before their
issue time.
"""
from __future__ import annotations

import logging
import math
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .splits import DEFAULT_ORIGIN, ORIGINS

logger = logging.getLogger(__name__)

ZENODO_RECORD = 4656117
ZIP_NAME = 'nn5_daily_dataset_without_missing_values.zip'
TSF_NAME = 'nn5_daily_dataset_without_missing_values.tsf'
ZIP_MD5 = 'b208d822caac412a881b52452467a0bb'
URL = (f'https://zenodo.org/api/records/{ZENODO_RECORD}/files/{ZIP_NAME}/content')
CACHE_NAME = 'nn5_daily_v1.parquet'       # bump when preprocessing changes
RAW_DIR = 'data/raw/nn5'
PROCESSED_DIR = 'data/processed'

START = pd.Timestamp('1996-03-18')
N_DAYS = 791
END = START + pd.Timedelta(days=N_DAYS - 1)     # 1998-05-17
N_SERIES = 111
PERIOD = 7               # weekly seasonality in days
HORIZON = 28             # four weeks ahead (= M5)
N_ISSUE_DAYS = PERIOD    # one forecast from every day of the test week
SERIES_SEED = 19960318   # fixed DATA seed for --n-series draws (smoke tests)
DEFAULT_N_SERIES = 0     # 0 = all 111
# Rolling origins: first issue day (a Monday) per origin.  See the module doc.
ORIGIN_TEST_DAYS = {'O1': '1997-11-03', 'O2': '1998-01-19', 'O3': '1998-02-23',
                    'O4': '1997-09-29', 'O5': '1997-07-14'}
assert set(ORIGIN_TEST_DAYS) == set(ORIGINS)   # same names as the M5 origins (CLI choices)

_SERIES_RE = re.compile(r'^T\d{1,4}$')
_TSF_TS_FORMAT = '%Y-%m-%d %H-%M-%S'
_MAX_TSF_BYTES = 50_000_000                   # the real file is 1.5 MB


# ── .tsf parsing ────────────────────────────────────────────────────────────
@dataclass
class TsfData:
    """Parsed .tsf: header directives and one record per series."""
    attributes: list            # [(name, type)] in file order
    frequency: str | None
    horizon: int | None
    missing: bool | None
    equal_length: bool | None
    series: list                # [{attr: value, ..., 'values': np.ndarray}]


def _parse_bool(v: str) -> bool:
    v = v.strip().lower()
    if v not in ('true', 'false'):
        raise ValueError(f'expected true/false, got {v!r}')
    return v == 'true'


def parse_tsf(text: str) -> TsfData:
    """Parse the Monash .tsf text format; strings and numbers only.

    Header lines start with '@' (@relation, @attribute <name> <type>,
    @frequency, @horizon, @missing, @equallength), then '@data'; '#' lines are
    comments.  Each data line is '<attr1>:<attr2>:...:<v1>,<v2>,...'.  Date
    attributes use the .tsf time format 'YYYY-MM-DD HH-MM-SS' (no colons, so
    ':' splitting is unambiguous).  '?' (missing) raises: this loader is for
    the no-missing-values file.
    """
    attrs: list = []
    freq = horizon = missing = equal = None
    series = []
    in_data = False
    for ln, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if not in_data:
            if not line.startswith('@'):
                raise ValueError(f'line {ln}: expected a header directive, got {line[:40]!r}')
            key, _, rest = line[1:].partition(' ')
            key = key.lower()
            rest = rest.strip()
            if key == 'attribute':
                parts = rest.split()
                if len(parts) != 2 or parts[1] not in ('string', 'numeric', 'date'):
                    raise ValueError(f'line {ln}: bad @attribute {rest!r}')
                attrs.append((parts[0], parts[1]))
            elif key == 'frequency':
                freq = rest
            elif key == 'horizon':
                horizon = int(rest)
            elif key == 'missing':
                missing = _parse_bool(rest)
            elif key == 'equallength':
                equal = _parse_bool(rest)
            elif key == 'data':
                if not attrs:
                    raise ValueError('@data before any @attribute')
                in_data = True
            elif key == 'relation':
                pass
            else:
                raise ValueError(f'line {ln}: unknown directive @{key}')
            continue
        fields = line.split(':')
        if len(fields) != len(attrs) + 1:
            raise ValueError(f'line {ln}: {len(fields)} fields, expected {len(attrs) + 1}')
        rec = {}
        for (name, typ), v in zip(attrs, fields[:-1]):
            if typ == 'date':
                rec[name] = pd.to_datetime(v, format=_TSF_TS_FORMAT)
            elif typ == 'numeric':
                rec[name] = float(v)
            else:
                rec[name] = v
        toks = fields[-1].split(',')
        if '?' in toks:
            raise ValueError(f'line {ln}: missing values (?) are not supported')
        vals = np.array([float(t) for t in toks], dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f'line {ln}: non-finite values')
        rec['values'] = vals
        series.append(rec)
    if not in_data:
        raise ValueError('no @data section')
    return TsfData(attrs, freq, horizon, missing, equal, series)


def tsf_to_wide(tsf: TsfData) -> pd.DataFrame:
    """Daily wide frame (date x series) from a parsed NN5 .tsf, validated.

    Requires daily frequency, the series_name / start_timestamp attributes,
    names like T<n>, one common start and length, non-negative values.
    """
    if tsf.frequency != 'daily':
        raise ValueError(f'expected @frequency daily, got {tsf.frequency!r}')
    names = [a for a, _ in tsf.attributes]
    if names != ['series_name', 'start_timestamp']:
        raise ValueError(f'unexpected attributes {names}')
    if not tsf.series:
        raise ValueError('no series')
    ids = [r['series_name'] for r in tsf.series]
    bad = [i for i in ids if not _SERIES_RE.match(i)]
    if bad or len(set(ids)) != len(ids):
        raise ValueError(f'bad or duplicate series names (first bad: {bad[:3]})')
    starts = {r['start_timestamp'] for r in tsf.series}
    lengths = {len(r['values']) for r in tsf.series}
    if len(starts) != 1 or len(lengths) != 1:
        raise ValueError(f'series do not share one start/length: {len(starts)} starts, '
                         f'lengths {sorted(lengths)[:5]}')
    start, n = starts.pop(), lengths.pop()
    if start != start.normalize():
        raise ValueError(f'start {start} is not midnight')
    M = np.stack([r['values'] for r in tsf.series], axis=1)
    if (M < 0).any():
        raise ValueError('negative withdrawals')
    idx = pd.date_range(start, periods=n, freq='D', name='date')
    order = np.argsort([int(i[1:]) for i in ids])          # T1, T2, ..., T111
    return pd.DataFrame(M[:, order], index=idx, columns=[ids[k] for k in order])


def _read_tsf_text(raw_dir: Path) -> str:
    """The .tsf text, from the extracted file or straight from the zip."""
    tsf = raw_dir / TSF_NAME
    if tsf.exists():
        if tsf.stat().st_size > _MAX_TSF_BYTES:
            raise ValueError(f'{tsf} is implausibly large')
        return tsf.read_text(encoding='utf-8')
    z = raw_dir / ZIP_NAME
    if not z.exists():
        raise FileNotFoundError(f'neither {tsf} nor {z} exists. Download the Zenodo zip '
                                f'into {raw_dir}: {URL}')
    with zipfile.ZipFile(z) as zf:
        if TSF_NAME not in zf.namelist():
            raise ValueError(f'{z} has no member {TSF_NAME} (members: {zf.namelist()[:5]})')
        if zf.getinfo(TSF_NAME).file_size > _MAX_TSF_BYTES:
            raise ValueError(f'{z}:{TSF_NAME} is implausibly large')
        return zf.read(TSF_NAME).decode('utf-8')


def daily_wide(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, rebuild: bool = False,
               expect_published: bool = True) -> pd.DataFrame:
    """Daily withdrawals of all 111 ATMs (date x T1..T111); cached as parquet.

    expect_published: when parsing the raw file, require the published shape
    (111 series, 791 days from START); tests on small synthetic files turn it off.
    """
    cache = Path(processed_dir) / CACHE_NAME
    if cache.exists() and not rebuild:
        w = pd.read_parquet(cache)
        w.index = pd.DatetimeIndex(w.index, name='date')
        return w
    w = tsf_to_wide(parse_tsf(_read_tsf_text(Path(raw_dir))))
    if expect_published and (w.shape != (N_DAYS, N_SERIES) or w.index[0] != START):
        raise ValueError(f'NN5 file has shape {w.shape} from {w.index[0].date()}; expected '
                         f'({N_DAYS}, {N_SERIES}) from {START.date()}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Per-process temp name + atomic rename (see electricity.hourly_wide).
    tmp = cache.with_name(f'{cache.stem}.{os.getpid()}.tmp.parquet')
    w.to_parquet(tmp)
    tmp.replace(cache)
    logger.info(f'NN5: cached {w.shape} → {cache}')
    return w


# ── series draw and long frame ──────────────────────────────────────────────
def choose_series(ids, n: int, seed: int = SERIES_SEED) -> list[str]:
    """Deterministic draw of n series; n <= 0 or n >= len -> all.

    Seeded permutation, so the n-set is a prefix of any larger draw.
    """
    pool = sorted(ids, key=lambda s: int(s[1:]))
    if n <= 0 or n >= len(pool):
        return pool
    perm = np.random.default_rng(seed).permutation(len(pool))
    return sorted((pool[i] for i in perm[:n]), key=lambda s: int(s[1:]))


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Long frame: id, date, sales (= withdrawals), t (days since the first row), dow."""
    ts = pd.DatetimeIndex(wide.index)
    n_t, n_c = len(ts), wide.shape[1]
    t = ((ts - ts[0]) // pd.Timedelta(days=1)).to_numpy().astype(np.int64)
    return pd.DataFrame({
        'id': np.repeat(np.asarray(wide.columns, dtype=object), n_t),
        'date': np.tile(ts.to_numpy(), n_c),
        'sales': wide.to_numpy().T.reshape(-1).astype(np.float64),
        't': np.tile(t, n_c),
        'dow': np.tile(ts.dayofweek.to_numpy(), n_c).astype(np.int8),
    })


def load_nn5(n_series: int = DEFAULT_N_SERIES, series_seed: int = SERIES_SEED,
             raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR,
             rebuild: bool = False) -> pd.DataFrame:
    """Long daily frame for n_series deterministically drawn ATMs (0 = all)."""
    w = daily_wide(raw_dir, processed_dir, rebuild=rebuild)
    return to_long(w[choose_series(w.columns, n_series, series_seed)])


# ── rolling origins ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SplitDays:
    """Dates of one origin's split.

    val, test_week and test are inclusive (first, last) day pairs; test is the
    actuals window the issue-day forecasts are scored on (34 days).
    """
    origin: str
    train_end: pd.Timestamp
    val: tuple
    test_week: tuple
    test: tuple

    @property
    def issue_times(self) -> pd.DatetimeIndex:
        """Forecast issue times: every day of the test week."""
        return pd.date_range(self.test_week[0], self.test_week[1], freq='D')


def eval_days(horizon: int = HORIZON, n_issue: int = N_ISSUE_DAYS) -> int:
    """Days of actuals needed from test_start: n_issue - 1 + horizon (34)."""
    return n_issue - 1 + horizon


def split_nn5(df: pd.DataFrame, origin: str = DEFAULT_ORIGIN, horizon: int = HORIZON,
              n_issue: int = N_ISSUE_DAYS):
    """(train, val, test, SplitDays) for one origin; train < val < test, nothing after.

    test_start = ORIGIN_TEST_DAYS[origin].  val = [test_start - horizon,
    test_start), train = everything before val, test = the n_issue - 1 +
    horizon days from test_start.  Raises unless every series has a complete
    val and test window.
    """
    if origin not in ORIGIN_TEST_DAYS:
        raise ValueError(f'unknown origin {origin!r}; expected one of {sorted(ORIGIN_TEST_DAYS)}')
    day = pd.Timedelta(days=1)
    test_start = pd.Timestamp(ORIGIN_TEST_DAYS[origin])
    n_eval = eval_days(horizon, n_issue)
    test_last = test_start + (n_eval - 1) * day
    val_start = test_start - horizon * day
    dates = pd.to_datetime(df['date'])
    if dates.max() < test_last:
        raise ValueError(f'origin {origin}: data end {dates.max()} is before the last '
                         f'target day {test_last} ({n_eval} days from {test_start})')
    tr = df[dates < val_start].copy()
    va = df[(dates >= val_start) & (dates < test_start)].copy()
    te = df[(dates >= test_start) & (dates <= test_last)].copy()
    ids = df['id'].unique()
    if (va.groupby('id').size().reindex(ids).ne(horizon).any()
            or te.groupby('id').size().reindex(ids).ne(n_eval).any()):
        raise ValueError('val/test windows are not complete for every series; '
                         'is the daily grid complete?')
    sd = SplitDays(origin=origin,
                   train_end=pd.Timestamp(tr['date'].max()),
                   val=(val_start, test_start - day),
                   test_week=(test_start, test_start + (n_issue - 1) * day),
                   test=(test_start, test_last))
    return tr, va, te, sd


def origin_windows_disjoint(horizon: int = HORIZON, n_issue: int = N_ISSUE_DAYS) -> bool:
    """Do the origins' target windows pairwise not overlap?  (Design check.)"""
    n = eval_days(horizon, n_issue)
    starts = sorted(pd.Timestamp(d) for d in ORIGIN_TEST_DAYS.values())
    return all((b - a).days >= n for a, b in zip(starts, starts[1:]))


def windows_per_series(train_days: int, stride: int, context: int = 56,
                       horizon: int = HORIZON) -> int:
    """Training windows one series of `train_days` days yields at `stride`."""
    return max(0, math.floor((train_days - context - horizon) / stride) + 1)
