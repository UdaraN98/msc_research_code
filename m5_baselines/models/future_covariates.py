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

    def __init__(self, df: pd.DataFrame):
        if 'date' not in df.columns:
            raise ValueError("FutureCovariates needs a 'date' column")
        u = (df.drop_duplicates(subset='date')
               .sort_values('date')
               .reset_index(drop=True))
        self.dates = pd.to_datetime(u['date']).to_numpy().astype('datetime64[ns]')
        self.M = _build_matrix(u)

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
            first = pd.Timestamp(d[out_of_range][0]).date()
            msg = (f'{n_bad} of {len(d)} requested dates are not in the covariate '
                   f'range {pd.Timestamp(self.dates[0]).date()}..'
                   f'{pd.Timestamp(self.dates[-1]).date()} (first: {first}). '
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
        return self.merge(FutureCovariates(df))

    def merge(self, other: 'FutureCovariates') -> 'FutureCovariates':
        """Union of two date ranges (e.g. train+val history and the test horizon)."""
        merged = object.__new__(FutureCovariates)
        all_d = np.concatenate([self.dates, other.dates])
        allM = np.concatenate([self.M, other.M], axis=0)
        keep = np.unique(all_d, return_index=True)[1]
        srt = np.argsort(all_d[keep])
        merged.dates = all_d[keep][srt]
        merged.M = allM[keep][srt]
        return merged
