"""
M5 Evaluation Metrics — Proper WRMSSE Implementation

Official M5 competition methodology:
  - 12 hierarchy levels; per-level weights = dollar-sales share within the level
  - RMSSE denominator = mean squared naive (day-1 diff) on active training history
    (active = from first non-zero sale day, per series)
  - Overall WRMSSE = simple mean of the 12 per-level weighted RMSSEs

Usage (from run_pipeline.py):
    results = compute_wrmsse(
        train_bottom=train_df[['id','date','sales','sell_price']],
        test_bottom=test_df[['id','date','sales']],
        pred_bottom=preds_df,     # columns: series_id, date, point_forecast
        S=S_matrix,               # scipy sparse (n_all × n_bottom)
        series_order=order,       # dict: {'bottom': [...], 'all': [...]}
        hierarchy_levels=levels,  # dict: {'Level_1': [...], ..., 'Level_12': [...]}
    )
"""

import numpy as np
import pandas as pd
import logging
from scipy import sparse
from typing import Optional

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Core RMSSE formula (single series)
# ──────────────────────────────────────────────────────────────────────────────

def _rmsse_single(train_y: np.ndarray, test_y: np.ndarray, pred_y: np.ndarray) -> float:
    """
    RMSSE for one time series — M5 convention.

    Active training history starts at the first non-zero sale day.
    Series that never sold → RMSSE = 0 (per official scorer).
    """
    if train_y.size == 0 or test_y.size == 0:
        return 0.0

    active = np.flatnonzero(train_y > 0)
    if active.size == 0:
        return 0.0
    train_active = train_y[int(active[0]):]

    if train_active.size < 2:
        return 0.0

    scale = float(np.mean(np.diff(train_active) ** 2))
    if scale == 0.0:
        return 0.0

    mse = float(np.mean((test_y - pred_y) ** 2))
    return float(np.sqrt(mse / scale))


# ──────────────────────────────────────────────────────────────────────────────
#  Matrix builder (long → wide, canonical ordering)
# ──────────────────────────────────────────────────────────────────────────────

def _build_matrix(
    df: pd.DataFrame,
    id_col: str,
    date_col: str,
    value_col: str,
    id_order: list,
    date_order: list,
) -> np.ndarray:
    """Pivot long-format DataFrame → (n_ids × n_dates) float64 array."""
    pv = df[[id_col, date_col, value_col]].pivot_table(
        index=id_col, columns=date_col, values=value_col,
        aggfunc='sum', fill_value=0.0,
    )
    return (
        pv.reindex(index=id_order, columns=date_order, fill_value=0.0)
        .values.astype(np.float64)
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Dollar-sales weight vector (all levels)
# ──────────────────────────────────────────────────────────────────────────────

def _dollar_weights(
    train_bottom: pd.DataFrame,
    bottom_ids: list,
    S_arr: np.ndarray,
) -> np.ndarray:
    """
    Compute unnormalized dollar-sales aggregate for every series in S row order.

    Formula: sum_{last 28 train days} (sales_i × sell_price_i) for bottom series,
    then aggregate: dollar_all = S @ dollar_bottom.

    Normalization (to weights within each level) happens in compute_wrmsse.
    """
    n_bottom = len(bottom_ids)
    bottom_dollar = np.zeros(n_bottom, dtype=np.float64)

    if 'sell_price' in train_bottom.columns:
        max_date = train_bottom['date'].max()
        cutoff   = max_date - pd.Timedelta(days=27)
        window   = train_bottom[train_bottom['date'] >= cutoff].copy()
        window['_ds'] = window['sales'] * window['sell_price']
        ds = window.groupby('id')['_ds'].sum().reindex(bottom_ids, fill_value=0.0)
        bottom_dollar[:] = ds.values
    else:
        logger.warning("sell_price not present — using volume as dollar-weight proxy")
        max_date = train_bottom['date'].max()
        cutoff   = max_date - pd.Timedelta(days=27)
        window   = train_bottom[train_bottom['date'] >= cutoff]
        vol = window.groupby('id')['sales'].sum().reindex(bottom_ids, fill_value=0.0)
        bottom_dollar[:] = vol.values

    return S_arr @ bottom_dollar   # shape (n_all,)


# ──────────────────────────────────────────────────────────────────────────────
#  Main WRMSSE function
# ──────────────────────────────────────────────────────────────────────────────

def compute_wrmsse(
    train_bottom: pd.DataFrame,
    test_bottom: pd.DataFrame,
    pred_bottom: pd.DataFrame,
    S: sparse.csr_matrix,
    series_order: dict,
    hierarchy_levels: dict,
) -> dict:
    """
    Official M5 WRMSSE across all 12 hierarchy levels.

    Parameters
    ----------
    train_bottom : DataFrame with columns [id, date, sales, (sell_price)]
        Bottom-level (item×store) training actuals.  sell_price is optional
        but required for dollar-weighted WRMSSE; if absent, volume is used.
    test_bottom : DataFrame with columns [id, date, sales]
        Bottom-level test actuals.
    pred_bottom : DataFrame with columns [series_id, date, point_forecast]
        Bottom-level point forecasts.  Any aggregate-level rows are silently
        ignored; aggregation is handled via S.
    S : scipy sparse CSR matrix, shape (n_all × n_bottom)
        Summing matrix from hierarchy.py — rows ordered by series_order['all'].
    series_order : dict
        {'bottom': [list of bottom-level ids, matching S column order],
         'all':    [list of all series ids, matching S row order]}
    hierarchy_levels : dict
        {'Level_1': [...], ..., 'Level_12': [...]}  — same ordering as series_order['all'].

    Returns
    -------
    dict with keys:
        wrmsse           : float — overall WRMSSE (mean of 12 level values)
        per_level        : dict[level_key → float]
        per_series       : DataFrame[series_id, rmsse]  — all n_all series
        mean_rmsse       : float — unweighted mean RMSSE at the bottom level
    """
    bottom_ids = series_order['bottom']
    all_ids    = series_order['all']
    n_bottom   = len(bottom_ids)
    n_all      = len(all_ids)

    logger.info(f"WRMSSE: {n_all} total series ({n_bottom} bottom-level)")

    # ── Canonical date orders ────────────────────────────────────────────────
    train_dates = sorted(train_bottom['date'].unique())
    test_dates  = sorted(test_bottom['date'].unique())

    # ── Bottom-level matrices (series × days) ────────────────────────────────
    train_mat = _build_matrix(train_bottom, 'id', 'date', 'sales', bottom_ids, train_dates)
    test_mat  = _build_matrix(test_bottom,  'id', 'date', 'sales', bottom_ids, test_dates)

    # Normalise pred column names
    pred_clean = (
        pred_bottom
        .rename(columns={'series_id': 'id', 'point_forecast': 'sales'})
        [lambda d: d['id'].isin(set(bottom_ids))]       # keep bottom only
    )
    pred_mat = _build_matrix(pred_clean, 'id', 'date', 'sales', bottom_ids, test_dates)
    pred_mat = np.clip(pred_mat, 0.0, None)             # forecasts can't be negative

    # ── Aggregate through S ──────────────────────────────────────────────────
    S_arr   = S.toarray().astype(np.float64)            # (n_all × n_bottom)
    train_A = S_arr @ train_mat                         # (n_all × n_train_days)
    test_A  = S_arr @ test_mat                          # (n_all × n_test_days)
    pred_A  = S_arr @ pred_mat                          # (n_all × n_test_days)

    # ── Dollar-sales weights (unnormalized across all series) ────────────────
    dollar_unnorm = _dollar_weights(train_bottom, bottom_ids, S_arr)  # (n_all,)

    # ── Per-series RMSSE ─────────────────────────────────────────────────────
    rmsse_arr = np.array(
        [_rmsse_single(train_A[i], test_A[i], pred_A[i]) for i in range(n_all)],
        dtype=np.float64,
    )

    per_series_df = pd.DataFrame({'series_id': all_ids, 'rmsse': rmsse_arr})

    # ── Per-level weighted RMSSE ─────────────────────────────────────────────
    all_to_idx = {sid: i for i, sid in enumerate(all_ids)}
    per_level  = {}

    for level_key, level_ids in sorted(hierarchy_levels.items()):
        idxs = np.array(
            [all_to_idx[s] for s in level_ids if s in all_to_idx], dtype=np.intp
        )
        if idxs.size == 0:
            continue

        lvl_dollar = dollar_unnorm[idxs]
        total = lvl_dollar.sum()
        w = lvl_dollar / total if total > 0 else np.ones(idxs.size) / idxs.size
        per_level[level_key] = float(np.dot(w, rmsse_arr[idxs]))

    wrmsse = float(np.mean(list(per_level.values()))) if per_level else 0.0

    # Bottom-level mean RMSSE (unweighted, useful as sanity check)
    bottom_start = n_all - n_bottom
    mean_rmsse   = float(rmsse_arr[bottom_start:].mean()) if n_bottom > 0 else 0.0

    logger.info(f"WRMSSE = {wrmsse:.4f}  |  Mean bottom RMSSE = {mean_rmsse:.4f}")
    for k in sorted(per_level):
        logger.info(f"  {k}: {per_level[k]:.4f}")

    return {
        'wrmsse':     wrmsse,
        'per_level':  per_level,
        'per_series': per_series_df,
        'mean_rmsse': mean_rmsse,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Legacy entry-point (backward compat with old run_pipeline calls)
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_wrmsse(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    S: Optional[sparse.csr_matrix] = None,
    series_order: Optional[dict] = None,
    hierarchy_levels: Optional[dict] = None,
) -> dict:
    """
    Wrapper: uses compute_wrmsse when hierarchy info is provided,
    otherwise falls back to mean bottom-level RMSSE.
    """
    if S is not None and series_order is not None and hierarchy_levels is not None:
        td = train_df.rename(columns={'series_id': 'id'})
        te = test_df.rename(columns={'series_id': 'id'})
        r  = compute_wrmsse(td, te, pred_df, S, series_order, hierarchy_levels)
        return {'wrmsse': r['wrmsse'], 'mean_rmsse': r['mean_rmsse'], 'per_level': r['per_level']}

    # Legacy path — plain mean RMSSE
    logger.warning("Hierarchy info absent — computing unweighted mean RMSSE (not proper WRMSSE)")
    merged = test_df.merge(pred_df, on=['series_id', 'date'], how='inner')
    train_grp = train_df.groupby('series_id')
    rmsse_list = []
    for sid, grp in merged.groupby('series_id'):
        if sid not in train_grp.groups:
            continue
        ty = train_grp.get_group(sid).sort_values('date')['sales'].values
        ey = grp.sort_values('date')['sales'].values
        py = grp.sort_values('date')['point_forecast'].values
        rmsse_list.append(_rmsse_single(ty, ey, py))
    val = float(np.mean(rmsse_list)) if rmsse_list else 0.0
    return {'wrmsse': val, 'mean_rmsse': val}
