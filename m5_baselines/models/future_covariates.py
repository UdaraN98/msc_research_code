"""
Known-future covariates for direct multi-step SSM forecasting.

Why this exists
---------------
`SSM_SAFE_FEATURE_COLS` deliberately excludes calendar columns, because
feeding them into the *encoder* window leaks the context's own dates and made
the model learn context-relative biases.  But that left the network with no
calendar signal at all, so the only way it could represent weekly seasonality
was **positionally** — output slot j learning a fixed weekday.  That works
only while every training window starts on the same weekday (STRIDE=7), and
silently rotates the entire forecast when the inference context ends on a
different weekday.  See PHASE0_FINDINGS.md.

The fix is the standard known-future-covariate design: calendar values are
known in advance for the *forecast* days, so they are supplied per horizon
step at the head rather than per context step at the encoder.  The network
no longer has to infer the weekday from position, which makes it robust to
any context alignment and lets STRIDE be chosen freely.

Four builders share one interface (rows_for / extend / merge / M / dates),
selected by config `future_covariates.builder` (see COVARIATE_BUILDERS):
`m5_daily` (the default, below), `hourly` (electricity), `daily` (NN5:
day-of-week + month from the date alone) and `weekday` (day-of-week only: the
M5 ablation that separates the weekday columns from the other calendar ones),
the last three at the end of the module.

Layout (FUTURE_COV_DIM = 15)
----------------------------
    0-6   day-of-week one-hot (M5 `wday`, 1-7)
    7     snap flag
    8     has_event
    9-12  is_sporting / is_cultural / is_national / is_religious
    13-14 month sin/cos (annual seasonality, continuous)
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Column names read from the engineered feature frame.
_EVENT_COLS = ('is_sporting', 'is_cultural', 'is_national', 'is_religious')

# Columns read off the engineered feature frame to build the matrix.  Callers
# must carry these through any column subsetting, or the covariates silently
# come out as zeros.
SOURCE_COLS = ('wday', 'month', 'snap', 'has_event') + _EVENT_COLS

FUTURE_COV_DIM = 15


def _build_matrix(u: pd.DataFrame) -> np.ndarray:
    """Build the (n_days, FUTURE_COV_DIM) covariate matrix from unique dates."""
    n = len(u)
    M = np.zeros((n, FUTURE_COV_DIM), dtype=np.float32)

    # 0-6: day-of-week one-hot.  M5 `wday` is 1-7; fall back to the date's own
    # weekday when the column is absent so this never silently produces zeros.
    if 'wday' in u.columns:
        wd = u['wday'].to_numpy().astype(int) - 1
    else:
        wd = pd.to_datetime(u['date']).dt.dayofweek.to_numpy().astype(int)
    wd = np.clip(wd, 0, 6)
    M[np.arange(n), wd] = 1.0

    # 7-12: binary calendar flags
    for j, col in enumerate(('snap', 'has_event') + _EVENT_COLS, start=7):
        if col in u.columns:
            M[:, j] = u[col].to_numpy().astype(np.float32)

    # 13-14: smooth annual seasonality
    if 'month' in u.columns:
        mo = u['month'].to_numpy().astype(np.float32)
    else:
        mo = pd.to_datetime(u['date']).dt.month.to_numpy().astype(np.float32)
    M[:, 13] = np.sin(2 * np.pi * mo / 12.0)
    M[:, 14] = np.cos(2 * np.pi * mo / 12.0)
    return M


class FutureCovariates:
    """Date-indexed lookup for horizon-aligned calendar covariates.

    Calendar values are identical across series for a given date, so one
    matrix serves every series.  Lookup is vectorised via searchsorted.
    """

    dim = FUTURE_COV_DIM
    # Columns fit() must carry through for this builder (see SOURCE_COLS).
    source_cols = SOURCE_COLS
    # Spacing of consecutive forecast steps: predict() lays the horizon out as
    # pd.date_range(context_end + step, periods=horizon, freq=freq).
    freq = 'D'
    step = pd.Timedelta(days=1)

    def __init__(self, df: pd.DataFrame):
        if 'date' not in df.columns:
            raise ValueError(f"{type(self).__name__} needs a 'date' column")
        u = (df.drop_duplicates(subset='date')
               .sort_values('date')
               .reset_index(drop=True))
        self.dates = pd.to_datetime(u['date']).to_numpy().astype('datetime64[ns]')
        self.M = self._build(u)

    @staticmethod
    def _build(u: pd.DataFrame) -> np.ndarray:
        return _build_matrix(u)

    @staticmethod
    def _show(ts: pd.Timestamp):
        """How a date is printed in error messages (a day, for daily data)."""
        return ts.date()

    def __len__(self) -> int:
        return len(self.dates)

    def rows_for(self, dates, strict: bool = True) -> np.ndarray:
        """(n,) datetimes → (n, FUTURE_COV_DIM).

        Raises on dates outside the known range.  Silent clamping was a real
        bug: an instance built from train+val does not cover the forecast
        horizon, so every horizon day collapsed onto the last training day's
        calendar row — all 28 days reported the same weekday, defeating the
        entire point of a known-future covariate while looking fine.
        Call `extend()` with the horizon's calendar before predicting.
        """
        d = pd.to_datetime(pd.Series(dates)).to_numpy().astype('datetime64[ns]')
        idx = np.searchsorted(self.dates, d)
        out_of_range = (idx >= len(self.dates)) | (
            (idx < len(self.dates)) & (self.dates[np.clip(idx, 0, len(self.dates) - 1)] != d)
        )
        if out_of_range.any():
            n_bad = int(out_of_range.sum())
            first = self._show(pd.Timestamp(d[out_of_range][0]))
            msg = (f'{n_bad} of {len(d)} requested dates are not in the covariate '
                   f'range {self._show(pd.Timestamp(self.dates[0]))}..'
                   f'{self._show(pd.Timestamp(self.dates[-1]))} (first: {first}). '
                   'Extend the covariates with the forecast horizon.')
            if strict:
                raise KeyError(msg)
            logger.warning(msg)
        idx = np.clip(idx, 0, len(self.dates) - 1)
        return self.M[idx]

    def extend(self, df: pd.DataFrame) -> 'FutureCovariates':
        """Return a copy covering this instance's dates plus df's.

        Calendar values are deterministic functions of the date and known in
        advance, so folding in the forecast horizon's calendar is not leakage —
        it is the premise of a known-future covariate.
        """
        return self.merge(type(self)(df))

    def merge(self, other: 'FutureCovariates') -> 'FutureCovariates':
        """Union of two date ranges (e.g. train+val history and the test horizon)."""
        if type(other) is not type(self):
            # Different builders have different column layouts; stacking their
            # rows would silently mix meanings under one column index.
            raise TypeError(f'cannot merge {type(other).__name__} into '
                            f'{type(self).__name__}')
        merged = object.__new__(type(self))
        all_d = np.concatenate([self.dates, other.dates])
        allM = np.concatenate([self.M, other.M], axis=0)
        keep = np.unique(all_d, return_index=True)[1]
        srt = np.argsort(all_d[keep])
        merged.dates = all_d[keep][srt]
        merged.M = allM[keep][srt]
        return merged


# ─────────────────────────────────────────────────────────────────────────────
# Hourly calendar (electricity, seasonal period P = 24)
#
# Layout (HOURLY_COV_DIM = 31)
#     0-23   hour-of-day one-hot (0-23)
#     24-30  day-of-week one-hot (Monday = 0)
#
# Both are deterministic functions of the timestamp, so this builder reads the
# 'date' column only and needs no source columns: it cannot silently produce
# zeros because a column was dropped on the way in.

HOURLY_COV_DIM = 31


def _build_hourly_matrix(u: pd.DataFrame) -> np.ndarray:
    """(n_hours, HOURLY_COV_DIM) from unique hourly timestamps."""
    ts = pd.DatetimeIndex(pd.to_datetime(u['date']))
    off_hour = ts != ts.floor('h')
    if off_hour.any():
        raise ValueError(f'HourlyCovariates needs timestamps on the hour; '
                         f'{int(off_hour.sum())} are not (first: {ts[off_hour][0]})')
    n = len(ts)
    M = np.zeros((n, HOURLY_COV_DIM), dtype=np.float32)
    M[np.arange(n), ts.hour.to_numpy()] = 1.0
    M[np.arange(n), 24 + ts.dayofweek.to_numpy()] = 1.0
    return M


class HourlyCovariates(FutureCovariates):
    """Hour-of-day + day-of-week calendar keyed by hourly timestamp.

    Same interface and strictness as FutureCovariates: rows_for() raises on
    any timestamp it was not built with, so extend() it with the forecast
    horizon before predicting.
    """

    dim = HOURLY_COV_DIM
    source_cols = ()
    freq = 'h'
    step = pd.Timedelta(hours=1)

    @staticmethod
    def _build(u: pd.DataFrame) -> np.ndarray:
        return _build_hourly_matrix(u)

    @staticmethod
    def _show(ts: pd.Timestamp):
        return ts


# ─────────────────────────────────────────────────────────────────────────────
# Plain daily calendar (NN5, or any daily panel without M5's event columns)
#
# Layout (DAILY_COV_DIM = 9)
#     0-6   day-of-week one-hot (Monday = 0)
#     7-8   month sin/cos (annual seasonality, as m5_daily columns 13-14)
#
# Why not reuse m5_daily: its _build_matrix would fall back to the date for
# day-of-week and month and leave SNAP/events at zero, but fit() requires the
# M5 source columns (wday, month, snap, has_event, is_*) to be present, so a
# bare id/date/sales frame would have to carry six fabricated zero columns
# and a 'wday' in M5's Saturday = 1 encoding.  This builder reads the date
# only (source_cols = ()), like `hourly`.

DAILY_COV_DIM = 9


def _build_daily_matrix(u: pd.DataFrame) -> np.ndarray:
    """(n_days, DAILY_COV_DIM) from unique daily dates."""
    ts = pd.DatetimeIndex(pd.to_datetime(u['date']))
    off_day = ts != ts.normalize()
    if off_day.any():
        raise ValueError(f'DailyCovariates needs dates at midnight; '
                         f'{int(off_day.sum())} are not (first: {ts[off_day][0]})')
    n = len(ts)
    M = np.zeros((n, DAILY_COV_DIM), dtype=np.float32)
    M[np.arange(n), ts.dayofweek.to_numpy()] = 1.0
    mo = ts.month.to_numpy().astype(np.float32)
    M[:, 7] = np.sin(2 * np.pi * mo / 12.0)
    M[:, 8] = np.cos(2 * np.pi * mo / 12.0)
    return M


class DailyCovariates(FutureCovariates):
    """Day-of-week + month calendar keyed by date, built from the dates alone.

    Same interface and strictness as FutureCovariates (rows_for raises on a
    date it was not built with); the step is one day.
    """

    dim = DAILY_COV_DIM
    source_cols = ()

    @staticmethod
    def _build(u: pd.DataFrame) -> np.ndarray:
        return _build_daily_matrix(u)


WEEKDAY_COV_DIM = 7


class WeekdayCovariates(DailyCovariates):
    """Day-of-week one-hot only (Monday = 0): DailyCovariates without the month.

    With it the covariate design is exactly the seasonal dummy block, so any
    off-phase damage cannot come from events, SNAP or the annual terms.
    """

    dim = WEEKDAY_COV_DIM

    @staticmethod
    def _build(u: pd.DataFrame) -> np.ndarray:
        return _build_daily_matrix(u)[:, :WEEKDAY_COV_DIM]


# config future_covariates.builder -> class.  'm5_daily' is the default, so a
# config without the key builds exactly what it always did.
COVARIATE_BUILDERS = {
    'm5_daily': FutureCovariates,
    'hourly': HourlyCovariates,
    'daily': DailyCovariates,
    'weekday': WeekdayCovariates,
}
DEFAULT_BUILDER = 'm5_daily'


def get_builder(name: str | None = None) -> type:
    """Builder class for a config name (None -> the M5 daily default)."""
    name = DEFAULT_BUILDER if name is None else name
    if name not in COVARIATE_BUILDERS:
        raise ValueError(f'unknown future_covariates.builder {name!r}; '
                         f'expected one of {sorted(COVARIATE_BUILDERS)}')
    return COVARIATE_BUILDERS[name]
