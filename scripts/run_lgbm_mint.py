"""
LightGBM + MinTrace (MinT) Baseline
=====================================
Loads saved LightGBM bottom-level forecasts from the artifact directory,
applies hierarchical reconciliation via hierarchicalforecast's MinTrace
(method='ols'), and evaluates WRMSSE.

This produces the Experiment E baseline: LightGBM as the base forecaster
with offline MinT reconciliation, comparable to the Mamba Stage-2 variants.

Prerequisites
-------------
  • LightGBM forecasts must already exist at:
      artifacts/seed_{seed}/lightgbm_forecasts.csv
    (produced by scripts/run_pipeline.py)
  • Processed data at data/processed/:
      S_matrix.npz, series_ordering.json, hierarchy_levels.json,
      features.parquet

Dependencies
------------
  hierarchicalforecast  (listed in pyproject.toml)
  lightgbm, pandas, scipy, torch, yaml

Usage
-----
  uv run python scripts/run_lgbm_mint.py
  uv run python scripts/run_lgbm_mint.py --seed 1
  uv run python scripts/run_lgbm_mint.py --method ols   # or wls_struct, wls_var, mint_shrink

Outputs
-------
  artifacts/seed_{seed}/lgbm_mint_{method}_forecasts.csv
  artifacts/seed_{seed}/lgbm_mint_{method}_wrmsse.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import scipy.sparse
import yaml

from m5_baselines.evaluation.metrics import compute_wrmsse

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  MinTrace reconciliation via hierarchicalforecast
# ─────────────────────────────────────────────────────────────────────────────

def _apply_mint(
    bottom_forecasts: np.ndarray,
    S_dense: np.ndarray,
    train_residuals: np.ndarray | None,
    method: str,
) -> np.ndarray:
    """
    Apply MinTrace reconciliation to bottom-level forecasts.

    Parameters
    ----------
    bottom_forecasts : (n_bottom, H) — base LightGBM forecasts (unnormalized).
    S_dense          : (n_all, n_bottom) summing matrix.
    train_residuals  : (n_bottom, n_train_days) in-sample residuals for
                       covariance estimation (required for wls_var / mint_shrink;
                       ignored for ols / wls_struct).
    method           : 'ols' | 'wls_struct' | 'wls_var' | 'mint_shrink'

    Returns
    -------
    reconciled_bottom : (n_bottom, H) reconciled bottom-level forecasts.
    """
    try:
        from hierarchicalforecast.methods import MinTrace
    except ImportError:
        raise ImportError(
            "hierarchicalforecast is required. Install with: uv add hierarchicalforecast"
        )

    n_all, n_bottom = S_dense.shape
    H = bottom_forecasts.shape[1]

    # Expand bottom to all levels via S
    all_forecasts = S_dense @ bottom_forecasts  # (n_all, H)

    # hierarchicalforecast expects shape (n_series, horizon) for Y_hat_df;
    # it works directly with the S matrix in numpy form.
    mt = MinTrace(method=method)

    if train_residuals is not None and method in ('wls_var', 'mint_shrink'):
        # Residuals for variance/shrinkage: (n_all, n_train)
        all_residuals = S_dense @ train_residuals
    else:
        all_residuals = None

    # Reconcile each horizon step independently (MinTrace is cross-sectional)
    reconciled_all = np.zeros_like(all_forecasts)
    for h in range(H):
        yhat_h = all_forecasts[:, h]  # (n_all,)
        res_h  = all_residuals[:, :] if all_residuals is not None else None
        rec_h  = mt.reconcile(
            S=S_dense,
            y_hat=yhat_h,
            residuals=res_h,
        )
        reconciled_all[:, h] = rec_h

    # Extract reconciled bottom level (last n_bottom rows of S give identity)
    # Bottom rows of S are the identity block: S[-n_bottom:] = I_n_bottom
    return reconciled_all[-n_bottom:, :]


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--artifacts-dir', default='artifacts')
    parser.add_argument(
        '--method', default='ols',
        choices=['ols', 'wls_struct', 'wls_var', 'mint_shrink'],
        help='MinTrace covariance method (default: ols)',
    )
    parser.add_argument(
        '--lgbm-forecast-file', default=None,
        help='Path to LightGBM forecast CSV (default: artifacts/seed_{seed}/lightgbm_forecasts.csv)',
    )
    args = parser.parse_args()

    with open('configs/default.yaml') as f:
        config = yaml.safe_load(f)

    proc    = Path(config['data']['processed_dir'])
    horizon = int(config['forecast']['horizon'])
    art     = Path(args.artifacts_dir) / f'seed_{args.seed}'
    art.mkdir(parents=True, exist_ok=True)

    out_fc_path   = art / f'lgbm_mint_{args.method}_forecasts.csv'
    out_wrmsse_path = art / f'lgbm_mint_{args.method}_wrmsse.json'

    # ── Load hierarchy ────────────────────────────────────────────────────────
    log.info('Loading hierarchy …')
    S_sp = scipy.sparse.load_npz(proc / 'S_matrix.npz')
    S_dense = S_sp.toarray().astype(np.float32)

    with open(proc / 'series_ordering.json') as f:
        order = json.load(f)
    with open(proc / 'hierarchy_levels.json') as f:
        hierarchy_levels = json.load(f)

    bottom_ids = order['bottom']
    n_bottom = len(bottom_ids)
    bottom_id_to_idx = {sid: i for i, sid in enumerate(bottom_ids)}

    log.info(f'  S: {S_dense.shape}  |  bottom: {n_bottom}')

    # ── Load data ─────────────────────────────────────────────────────────────
    log.info('Loading features …')
    features_df = pd.read_parquet(proc / 'features.parquet')
    features_df['date'] = pd.to_datetime(features_df['date'])

    max_day  = int(features_df['d_int'].max())
    test_days = list(range(max_day - horizon + 1, max_day + 1))
    val_days  = list(range(max_day - 2 * horizon + 1, max_day - horizon + 1))

    test_df  = features_df[features_df['d_int'].isin(test_days)].copy()
    val_df   = features_df[features_df['d_int'].isin(val_days)].copy()
    train_df = features_df[~features_df['d_int'].isin(test_days + val_days)].copy()

    train_bottom = train_df[['id', 'date', 'sales', 'sell_price']].copy()
    test_bottom  = test_df[['id', 'date', 'sales']].copy()

    # ── Load LightGBM forecasts ───────────────────────────────────────────────
    lgbm_path = args.lgbm_forecast_file or (art / 'lightgbm_forecasts.csv')
    lgbm_path = Path(lgbm_path)
    if not lgbm_path.exists():
        log.error(
            f'LightGBM forecast file not found: {lgbm_path}\n'
            'Run scripts/run_pipeline.py first to generate LightGBM forecasts.'
        )
        sys.exit(1)

    log.info(f'Loading LightGBM forecasts from {lgbm_path} …')
    lgbm_fc = pd.read_csv(lgbm_path, parse_dates=['date'])
    lgbm_fc = lgbm_fc.rename(columns={'series_id': 'id'}) if 'series_id' in lgbm_fc.columns else lgbm_fc

    # Build (n_bottom, H) forecast matrix from bottom-level series only
    test_dates = sorted(test_df['date'].unique())[:horizon]
    fc_matrix = np.zeros((n_bottom, horizon), dtype=np.float32)

    for uid, grp in lgbm_fc[lgbm_fc['id'].isin(bottom_id_to_idx)].groupby('id'):
        idx = bottom_id_to_idx[uid]
        grp_sorted = grp.set_index('date').reindex(test_dates)
        fc_matrix[idx] = grp_sorted['point_forecast'].fillna(0.0).values.astype(np.float32)

    log.info(f'  Forecast matrix: {fc_matrix.shape}  min={fc_matrix.min():.3f}  max={fc_matrix.max():.3f}')

    # ── Apply MinTrace ────────────────────────────────────────────────────────
    log.info(f'Applying MinTrace ({args.method}) …')

    # In-sample residuals (for wls_var / mint_shrink) — use train pivot
    train_residuals = None
    if args.method in ('wls_var', 'mint_shrink'):
        log.info('  Building in-sample residuals for covariance estimation …')
        train_pivot = (
            train_df[['id', 'date', 'sales']]
            .assign(date=lambda df: pd.to_datetime(df['date']))
            [lambda df: df['id'].isin(bottom_ids)]
            .pivot_table(index='id', columns='date', values='sales', fill_value=0.0)
            .reindex(index=bottom_ids)
            .fillna(0.0)
        )
        train_residuals = train_pivot.values.astype(np.float32)
        log.info(f'  Residuals shape: {train_residuals.shape}')

    reconciled_bottom = _apply_mint(fc_matrix, S_dense, train_residuals, args.method)
    reconciled_bottom = np.clip(reconciled_bottom, 0.0, None)

    log.info(f'  Reconciled: {reconciled_bottom.shape}')

    # ── Build output DataFrame ────────────────────────────────────────────────
    rows = []
    for i, uid in enumerate(bottom_ids):
        for h, d in enumerate(test_dates):
            rows.append({
                'series_id': uid,
                'date': d,
                'point_forecast': float(reconciled_bottom[i, h]),
                'lower': float(reconciled_bottom[i, h]),
                'upper': float(reconciled_bottom[i, h]),
            })
    out_fc = pd.DataFrame(rows)
    out_fc.to_csv(out_fc_path, index=False)
    log.info(f'  Forecasts → {out_fc_path}')

    # ── WRMSSE evaluation ─────────────────────────────────────────────────────
    log.info('Computing WRMSSE …')
    try:
        wres = compute_wrmsse(
            train_bottom=train_bottom,
            test_bottom=test_bottom,
            pred_bottom=out_fc,
            S=S_sp,
            series_order=order,
            hierarchy_levels=hierarchy_levels,
        )
        result = {
            'model': f'lgbm_mint_{args.method}',
            'base_model': 'lightgbm',
            'mint_method': args.method,
            'seed': args.seed,
            'wrmsse': round(wres['wrmsse'], 5),
            'mean_rmsse': round(wres['mean_rmsse'], 5),
            'per_level': {k: round(v, 5) for k, v in wres['per_level'].items()},
        }
        with open(out_wrmsse_path, 'w') as f:
            json.dump(result, f, indent=2)

        log.info(f'  WRMSSE = {result["wrmsse"]:.5f}  |  mean_RMSSE = {result["mean_rmsse"]:.5f}')
        log.info(f'  Per-level WRMSSE:')
        for lvl, val in sorted(result['per_level'].items(), key=lambda x: int(x[0].split('_')[1])):
            log.info(f'    {lvl}: {val:.5f}')
        log.info(f'  Results → {out_wrmsse_path}')
    except Exception as exc:
        log.error(f'WRMSSE computation failed: {exc}')
        raise

    log.info('Done.')


if __name__ == '__main__':
    main()
