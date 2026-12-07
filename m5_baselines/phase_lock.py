"""
Stride aliasing ("phase locking") — the arithmetic behind the M5 weekly-phase bug.

Training windows start at i = 0, s, 2s, ... and have a context of length L, so
window k's context ends at  e_k = L + k*s  (exclusive end index).  Modulo the
seasonal period P those ends take only

    { (L + k*s) mod P }  =  { L mod g + j*g : j = 0 .. P/g - 1 },   g = gcd(s, P)

i.e. P/g of the P phases.  With g = P (stride a multiple of the period, e.g.
stride 7 on daily data with a weekly cycle) every training context ends on the
SAME phase, so a direct multi-step model can encode seasonality by output
position alone; an inference context ending on a different phase then rotates
the whole seasonal pattern by

    offset = (e_inf - L) mod g          (0 = aligned)

which for M5 CA_1 was (1731 - 56) mod 7 = 2 days, measured exactly.

These helpers are model-agnostic: they need only the stride, period, context
length and where inference contexts end.

Window anchoring
----------------
Libraries differ in WHERE the stride grid is anchored, and that changes which
phases are trained.

anchor='start' (this repo's ssm_base, a plain `range(0, n, s)` loop): window k
starts at start + k*s, so its context ends at

    e_k = start + L + k*s.

anchor='end' (Darts and other samplers that count windows back from the series
end): let T be the training series' (exclusive) end and H the target length
of a window (Darts: output_chunk_length + output_chunk_shift).  The last
window's target is [T-H, T), so its context ends at T-H, and window k (k >= 0,
counted backwards) has its context end, i.e. its training origin, at

    e_k = T - H - k*s.

Mod P, {-k*s mod P : k >= 0} is the subgroup of multiples of g = gcd(s, P)
(the multiples of g are closed under negation), so

    { e_k mod P }  =  { (T - H) mod g + j*g : j = 0 .. P/g - 1 },

the same coset structure as the start-anchored case but with base
(T - H) mod g in place of (start + L) mod g: the context length drops out and
the series END fixes the phase.  An inference context ending at e_inf is then
offset by

    offset = (e_inf - (T - H)) mod g.

Corollary: predicting straight off the end of the training series
(e_inf = T, Darts' usual `fit(train); predict(n)`) gives offset = H mod g,
which is 0 whenever the window's target length is a multiple of the period
(M5: H = 28, P = 7).  Extending the inference series by D days past T (e.g.
appending the validation window) gives (D + H) mod g.  If `series_end`
already denotes the last training ORIGIN (origins at T - k*s), pass H = 0.
Under end anchoring, multi-series training anchors each series at its own end,
so series ending on different dates train on different phase sets.
"""
from __future__ import annotations

from math import gcd

import numpy as np


ANCHORS = ('start', 'end')


def _origin_base(context_len: int, start: int, anchor: str,
                 series_end: int | None, horizon: int) -> int:
    """One training origin (context end); all others differ by multiples of s."""
    if anchor == 'start':
        return start + context_len
    if anchor == 'end':
        if series_end is None:
            raise ValueError("anchor='end' needs series_end (the training series' end)")
        return series_end - horizon
    raise ValueError(f'anchor must be one of {ANCHORS}, got {anchor!r}')


def trained_phases(stride: int, period: int, context_len: int, start: int = 0, *,
                   anchor: str = 'start', series_end: int | None = None,
                   horizon: int = 0) -> list[int]:
    """Phases (mod period) at which training contexts end.

    anchor='start': windows start at start + k*stride (default; context ends
    at start + context_len + k*stride).  anchor='end': windows counted back
    from `series_end` (context ends at series_end - horizon - k*stride; see
    the module docstring for the derivation).
    """
    g = gcd(stride, period)
    base = _origin_base(context_len, start, anchor, series_end, horizon) % g
    return sorted((base + j * g) % period for j in range(period // g))


def phase_coverage(stride: int, period: int) -> float:
    """Fraction of the period's phases seen by training contexts (1/g ... 1)."""
    return 1.0 / gcd(stride, period)


def expected_offset(stride: int, period: int, context_len: int,
                    inference_end: int, start: int = 0, *, anchor: str = 'start',
                    series_end: int | None = None, horizon: int = 0) -> int:
    """Residual phase offset of an inference context ending at index inference_end.

    0 means the inference context ends on a trained phase.  Nonzero values are
    the rotation a purely positional model would apply (exact when g = period).
    anchor='start': (inference_end - context_len - start) mod g.
    anchor='end':   (inference_end - (series_end - horizon)) mod g.
    """
    g = gcd(stride, period)
    base = _origin_base(context_len, start, anchor, series_end, horizon)
    return (inference_end - base) % g


def phase_fingerprint(actual: np.ndarray, forecast: np.ndarray, period: int,
                      max_shift: int | None = None) -> dict:
    """Best circular shift aligning a forecast with the actuals.

    Works on any 1-D aggregate (e.g. a store total).  Returns the correlation at
    shift 0, the best shift and its correlation.  A correctly phased forecast
    has best_shift == 0; a phase-locked one has best_shift == -offset (mod P).
    This is the diagnostic that found the M5 bug, generalised from
    scripts/diagnose_phase_alignment.py.
    """
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    if a.shape != f.shape or a.ndim != 1:
        raise ValueError('actual and forecast must be 1-D and the same length')
    m = max_shift if max_shift is not None else period // 2

    def corr(x, y):
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    best = max(((corr(a, np.roll(f, k)), k) for k in range(-m, m + 1)),
               key=lambda t: (t[0], -abs(t[1])))
    return {'corr_shift0': corr(a, f), 'best_shift': int(best[1]),
            'corr_best': best[0]}


def shift_matches_offset(best_shift: int, offset: int, period: int) -> bool:
    """Is a fingerprint shift the one an aliasing offset predicts (shift == -offset mod P)?"""
    return (best_shift + offset) % period == 0


def aggregate_totals(forecast, actuals):
    """Daily totals over the (series, date) rows a forecast and the actuals share.

    forecast: DataFrame[series_id, date, point_forecast]; actuals:
    DataFrame[id, date, sales].  Returns (dates, actual_total, forecast_total).
    """
    import pandas as pd
    fc = (forecast.rename(columns={'series_id': 'id'})
          [['id', 'date', 'point_forecast']].copy())
    ac = actuals[['id', 'date', 'sales']].copy()
    fc['date'] = pd.to_datetime(fc['date'])
    ac['date'] = pd.to_datetime(ac['date'])
    m = fc.merge(ac, on=['id', 'date'], how='inner')
    if m.empty:
        raise ValueError('forecast and actuals share no (series, date) rows')
    tot = m.groupby('date')[['sales', 'point_forecast']].sum().sort_index()
    return (tot.index, tot['sales'].to_numpy(float),
            tot['point_forecast'].to_numpy(float))
