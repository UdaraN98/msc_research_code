"""
Rolling-origin temporal splits.

Every result in the project used to be scored on one window — the final 28
days, d_1914-1941 — and the weekly-phase fix was *found* on that window.  To
answer "selected on test", design decisions are now made on earlier
development origins and the final window is opened once, at the freeze:

    O1  test d_1858-1885   development
    O2  test d_1886-1913   development   (= the M5 "validation" window)
    O3  test d_1914-1941   final, sealed until the freeze (historical default)
    O4  test d_1830-1857   additional window (added 17 Dec, external review)
    O5  test d_1802-1829   additional window (added 17 Dec, external review)

O4 and O5 continue the 28-day steps backwards from O1.  No model in the project
had been scored on them when they were added.  Every M5 origin starts on a
Monday, so each has the same 2-day rotation offset at stride 7.

Each origin has a 28-day val window immediately before its test window, and a
train set of everything *strictly before* val.  Rows after the test window are
dropped: for an earlier origin they are the future.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Number of horizons back from the last available day.  O3 = 0 is the
# historical split, so the default reproduces every existing result.
ORIGINS: dict[str, int] = {'O1': 2, 'O2': 1, 'O3': 0, 'O4': 3, 'O5': 4}
DEFAULT_ORIGIN = 'O3'
DEV_ORIGINS = ('O1', 'O2')
EXTRA_ORIGINS = ('O4', 'O5')


@dataclass(frozen=True)
class SplitDays:
    origin: str
    train_end: int          # last train day (inclusive)
    val_days: list[int]
    test_days: list[int]


def split_days(max_day: int, horizon: int, origin: str = DEFAULT_ORIGIN) -> SplitDays:
    if origin not in ORIGINS:
        raise ValueError(f'unknown origin {origin!r}; expected one of {sorted(ORIGINS)}')
    test_end = max_day - ORIGINS[origin] * horizon
    test_days = list(range(test_end - horizon + 1, test_end + 1))
    val_days = list(range(test_days[0] - horizon, test_days[0]))
    return SplitDays(origin, val_days[0] - 1, val_days, test_days)


def rolling_origin_split(df: pd.DataFrame, horizon: int, origin: str = DEFAULT_ORIGIN,
                         day_col: str = 'd_int'):
    """Return (train_df, val_df, test_df, SplitDays) for one origin.

    train = d < first val day; val and test are the 28-day windows; nothing
    after the test window is returned.
    """
    days = split_days(int(df[day_col].max()), horizon, origin)
    d = df[day_col]
    train = df[d <= days.train_end].copy()
    val = df[d.isin(days.val_days)].copy()
    test = df[d.isin(days.test_days)].copy()
    return train, val, test, days
