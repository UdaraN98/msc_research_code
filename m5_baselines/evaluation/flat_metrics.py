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
