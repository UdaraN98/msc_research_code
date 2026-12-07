"""
Accuracy for a flat (non-hierarchical) panel — the electricity stride study.

    mean_rmsse      mean over series of RMSSE, M5 style: test RMSE scaled by
                    the in-sample one-step naive error on the training history
                    (m5_baselines.evaluation.metrics._rmsse_single), no weights,
                    no hierarchy.
    mae_rel_snaive  pooled MAE of the model / pooled MAE of the seasonal-naive
                    forecast (value one season earlier, from train+val).  < 1
                    beats seasonal naive.  Pooled = sum of |errors| over all
                    series and steps, so it is a ratio of totals, not a mean of
                    per-series ratios (those blow up when seasonal naive is
                    near-perfect on a flat series).
    snaive_mean_rmsse  mean_rmsse of seasonal naive itself, as a reference.

flat_scores() scores one forecast per series.  issue_rows() + scores_from_rows()
score rolling-origin forecasts (several issue times per series, as from
SSMGlobalBase.predict_at): the same metrics, pooled over whichever (issue time,
step) rows are passed, with seasonal naive taken from the actuals before each
issue time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import _rmsse_single


def seasonal_naive(context: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Repeat the last `season` values of context over the horizon."""
    if len(context) < season:
        raise ValueError(f'context of {len(context)} < season {season}')
    last = np.asarray(context[-season:], dtype=float)
    return last[np.arange(horizon) % season]


def flat_scores(train: pd.DataFrame, context: pd.DataFrame, test: pd.DataFrame,
                preds: pd.DataFrame, season: int) -> dict:
    """Score `preds` (series_id, date, point_forecast) against `test` (id, date, sales).

    train   : rows the RMSSE scale is computed on (training history only).
    context : rows the seasonal-naive forecast is taken from (train + val).
    Every test row must have a forecast; a missing one raises rather than
    scoring as zero.
    """
    p = preds.rename(columns={'series_id': 'id'})[['id', 'date', 'point_forecast']]
    m = test[['id', 'date', 'sales']].merge(p, on=['id', 'date'], how='left')
    if m['point_forecast'].isna().any():
        n = int(m['point_forecast'].isna().sum())
        raise ValueError(f'{n} of {len(m)} test rows have no forecast')

    tr = {k: g.sort_values('date')['sales'].to_numpy(float) for k, g in train.groupby('id')}
    cx = {k: g.sort_values('date')['sales'].to_numpy(float) for k, g in context.groupby('id')}
    rmsse, rmsse_sn, abs_m, abs_sn = [], [], 0.0, 0.0
    for uid, g in m.groupby('id'):
        g = g.sort_values('date')
        y = g['sales'].to_numpy(float)
        f = g['point_forecast'].to_numpy(float)
        sn = seasonal_naive(cx[uid], len(y), season)
        rmsse.append(_rmsse_single(tr[uid], y, f))
        rmsse_sn.append(_rmsse_single(tr[uid], y, sn))
        abs_m += float(np.abs(y - f).sum())
        abs_sn += float(np.abs(y - sn).sum())
    return {
        'mean_rmsse': float(np.mean(rmsse)),
        'mae_rel_snaive': abs_m / abs_sn if abs_sn > 0 else float('nan'),
        'snaive_mean_rmsse': float(np.mean(rmsse_sn)),
        'n_scored_series': len(rmsse),
    }


# ── rolling-origin (issue-hour) scoring ─────────────────────────────────────
def issue_rows(actuals: pd.DataFrame, preds: pd.DataFrame, season: int) -> pd.DataFrame:
    """One row per (series, issue time, step): actual y, forecast f, seasonal naive sn.

    actuals : DataFrame[id, date, sales], a regular grid per series holding
              every target and at least `season` rows before each issue time.
    preds   : DataFrame[series_id (or id), issue_time, date, point_forecast]
              (SSMGlobalBase.predict_at output).
    The seasonal-naive forecast for issue time tau uses only actuals before
    tau: step j gets the value at grid position pos(tau) - season +
    (j mod season).  Same issue times, same targets as the model.  A target
    with no actual, an issue time off the grid, or fewer than `season` rows
    before an issue time raises.
    """
    p = preds.rename(columns={'series_id': 'id'})[['id', 'issue_time', 'date', 'point_forecast']]
    p = p.assign(date=pd.to_datetime(p['date']), issue_time=pd.to_datetime(p['issue_time']))
    a = actuals[['id', 'date', 'sales']].copy()
    a['date'] = pd.to_datetime(a['date'])
    a = a.sort_values(['id', 'date']).reset_index(drop=True)
    a['pos'] = a.groupby('id').cumcount()
    m = p.merge(a[['id', 'date', 'sales']], on=['id', 'date'], how='left')
    if m['sales'].isna().any():
        raise ValueError(f'{int(m["sales"].isna().sum())} of {len(m)} forecast targets '
                         'have no actual')
    m = m.merge(a[['id', 'date', 'pos']].rename(columns={'date': 'issue_time',
                                                        'pos': 'issue_pos'}),
                on=['id', 'issue_time'], how='left')
    if m['issue_pos'].isna().any():
        raise ValueError('an issue time is not on the actuals grid')
    m = m.sort_values(['id', 'issue_time', 'date']).reset_index(drop=True)
    m['step'] = m.groupby(['id', 'issue_time']).cumcount()
    src = m['issue_pos'].astype(int).to_numpy() - season + m['step'].to_numpy() % season
    if (src < 0).any():
        raise ValueError(f'fewer than {season} actuals before an issue time')
    first_row = a.index.to_series().groupby(a['id']).min()   # id -> row of its pos 0
    m['sn'] = a['sales'].to_numpy(float)[m['id'].map(first_row).to_numpy() + src]
    return m.rename(columns={'sales': 'y', 'point_forecast': 'f'})[
        ['id', 'issue_time', 'date', 'step', 'y', 'f', 'sn']]


def scores_from_rows(train: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """flat_scores' metrics over issue_rows() output, pooled over every row given.

    Per series: RMSSE over all its (issue time, step) rows, scaled by the
    in-sample one-step naive error on `train`; then the mean over series.
    MAE vs seasonal naive is a ratio of totals over all rows.  With one issue
    time at the end of the context this equals flat_scores().
    """
    tr = {k: g.sort_values('date')['sales'].to_numpy(float) for k, g in train.groupby('id')}
    rmsse, rmsse_sn = [], []
    for uid, g in rows.groupby('id'):
        y, f, sn = (g[c].to_numpy(float) for c in ('y', 'f', 'sn'))
        rmsse.append(_rmsse_single(tr[uid], y, f))
        rmsse_sn.append(_rmsse_single(tr[uid], y, sn))
    abs_m = float(np.abs(rows['y'] - rows['f']).sum())
    abs_sn = float(np.abs(rows['y'] - rows['sn']).sum())
    return {
        'mean_rmsse': float(np.mean(rmsse)),
        'mae_rel_snaive': abs_m / abs_sn if abs_sn > 0 else float('nan'),
        'snaive_mean_rmsse': float(np.mean(rmsse_sn)),
        'n_scored_series': len(rmsse),
    }
