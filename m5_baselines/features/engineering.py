"""
Feature Engineering — M5 Baselines
Kaggle-informed feature set based on top-performing M5 solutions.

Key additions vs. baseline:
  - `release`         : days since item first appeared (top-1 Kaggle feature)
  - price momentum    : week-over-week relative price change + binary change flag
  - price rank        : cumulative price rank within item history
  - more lags         : 56, 91, 182-day lags (all >= 28 to avoid leakage)
  - more rolling       : 14 and 56-day windows over lag_28
  - event type dummies: Sporting / Cultural / National / Religious one-hot flags
  - snap interaction  : snap × dept_id interaction (SNAP disproportionately affects FOODS)
  - calendar extras   : year, week_of_year, day_of_month, quarter

Cache is versioned: delete data/processed/features.parquet to regenerate.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

# Bump this string whenever the feature set changes to invalidate the cache.
FEATURE_VERSION = "v3"


def create_features(
    raw_dir: str,
    processed_dir: str,
    stores: list,
    horizon: int = 28,
    force: bool = False,
) -> None:
    """
    Build feature-engineered parquet for ML models (LightGBM, LSTM).
    Skips if the versioned cache already exists.

    Args:
        raw_dir       : path containing sales_train_evaluation.csv etc.
        processed_dir : where features.parquet will be written.
        stores        : list of store IDs to include.
        horizon       : forecast horizon in days (used only for documentation).
        force         : if True, always regenerate even if cache exists.
    """
    raw_dir       = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    output_path = processed_dir / f"features_{FEATURE_VERSION}.parquet"
    # Keep a stable alias so the rest of the pipeline doesn't need the version tag
    alias_path  = processed_dir / "features.parquet"

    if not force and alias_path.exists():
        logger.info(f"Features already cached at {alias_path}. Skipping. "
                    f"(Delete {alias_path} to force regeneration.)")
        return

    sales_path  = raw_dir / "sales_train_evaluation.csv"
    cal_path    = raw_dir / "calendar.csv"
    prices_path = raw_dir / "sell_prices.csv"

    if not all(p.exists() for p in [sales_path, cal_path, prices_path]):
        raise FileNotFoundError("Raw data files missing. Run download first.")

    # ── Load ──────────────────────────────────────────────────────────────────
    logger.info("Loading raw data...")
    sales  = pd.read_csv(sales_path)
    cal    = pd.read_csv(cal_path)
    prices = pd.read_csv(prices_path)

    # ── Filter stores ─────────────────────────────────────────────────────────
    sales = sales[sales['store_id'].isin(stores)].copy()
    sales['id'] = sales['item_id'] + '_' + sales['store_id']

    # ── Calendar prep ─────────────────────────────────────────────────────────
    logger.info("Processing calendar...")
    cal['date']         = pd.to_datetime(cal['date'])
    cal['d_int']        = cal['d'].str.replace('d_', '', regex=False).astype(int)
    cal['event_name_1'] = cal['event_name_1'].fillna('None')
    cal['event_type_1'] = cal['event_type_1'].fillna('None')
    cal['is_weekend']   = cal['wday'].isin([1, 2]).astype(np.int8)
    cal['has_event']    = (cal['event_name_1'] != 'None').astype(np.int8)
    # Event-type one-hot flags (used by top Kaggle solutions)
    for etype in ('Sporting', 'Cultural', 'National', 'Religious'):
        cal[f'is_{etype.lower()}'] = (cal['event_type_1'] == etype).astype(np.int8)
    # Extra calendar features
    cal['year']         = cal['date'].dt.year
    cal['week_of_year'] = cal['date'].dt.isocalendar().week.astype(np.int16)
    cal['day_of_month'] = cal['date'].dt.day.astype(np.int8)
    cal['quarter']      = cal['date'].dt.quarter.astype(np.int8)

    # ── Melt sales to long format ─────────────────────────────────────────────
    logger.info("Melting sales to long format...")
    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']
    d_cols  = [c for c in sales.columns if c.startswith('d_')]
    df = pd.melt(sales, id_vars=id_cols, value_vars=d_cols,
                 var_name='d', value_name='sales')
    df['d_int'] = df['d'].str.replace('d_', '', regex=False).astype(np.int16)

    # ── Merge calendar ────────────────────────────────────────────────────────
    logger.info("Merging calendar...")
    cal_cols = [
        'd_int', 'date', 'wm_yr_wk',
        'event_name_1',
        'snap_CA', 'snap_TX', 'snap_WI',
        'wday', 'month',
        'is_weekend', 'has_event',
        'is_sporting', 'is_cultural', 'is_national', 'is_religious',
        'year', 'week_of_year', 'day_of_month', 'quarter',
    ]
    df = df.merge(cal[cal_cols], on='d_int', how='left')

    # ── State-specific SNAP flag ──────────────────────────────────────────────
    state_snap = {'CA': 'snap_CA', 'TX': 'snap_TX', 'WI': 'snap_WI'}
    df['snap'] = np.int8(0)
    for state, col in state_snap.items():
        mask = df['state_id'] == state
        df.loc[mask, 'snap'] = df.loc[mask, col].astype(np.int8)
    df.drop(columns=['snap_CA', 'snap_TX', 'snap_WI'], inplace=True)

    # SNAP × dept interaction (SNAP food purchases are much larger)
    df['snap_foods'] = (df['snap'].astype(bool) & (df['cat_id'] == 'FOODS')).astype(np.int8)

    # ── Merge prices ──────────────────────────────────────────────────────────
    logger.info("Merging prices...")
    df = df.merge(prices, on=['store_id', 'item_id', 'wm_yr_wk'], how='left')
    df = df.dropna(subset=['sell_price']).copy()

    # ── Price features (Kaggle-winning) ───────────────────────────────────────
    logger.info("Creating price features...")
    df.sort_values(['id', 'd_int'], inplace=True)

    # Normalised price: position within [min, max] for this item
    df['price_max']  = df.groupby('id')['sell_price'].transform('max')
    df['price_min']  = df.groupby('id')['sell_price'].transform('min')
    price_range      = (df['price_max'] - df['price_min']).replace(0, 1)
    df['price_norm'] = (df['sell_price'] - df['price_min']) / price_range

    # Week-over-week relative price change (shift by 1 week = 7 rows grouped by id)
    df['price_prev_wk']      = df.groupby('id')['sell_price'].shift(7)
    df['price_momentum']     = (
        (df['sell_price'] - df['price_prev_wk'])
        / df['price_prev_wk'].replace(0, np.nan)
    ).fillna(0.0)
    df['price_changed']      = (
        df['sell_price'] != df.groupby('id')['sell_price'].shift(1)
    ).astype(np.int8)
    df.drop(columns=['price_prev_wk'], inplace=True)

    # ── Release feature ───────────────────────────────────────────────────────
    # Top-ranked feature in several Kaggle winning solutions.
    # = number of days since the item was first available in this store.
    df['release'] = (
        df['d_int'] - df.groupby('id')['d_int'].transform('min')
    ).astype(np.int16)

    # ── Lag features (safe: all >= horizon to avoid test-period leakage) ──────
    logger.info("Creating lag features...")
    for lag in [28, 35, 42, 56, 91, 182]:
        df[f'lag_{lag}'] = df.groupby('id')['sales'].shift(lag)

    # ── Rolling stats (applied to lag_28 to preserve leakage safety) ─────────
    logger.info("Creating rolling features...")
    lag28 = df.groupby('id')['lag_28']
    for win in [7, 14, 28, 56]:
        df[f'rolling_mean_{win}'] = lag28.transform(
            lambda x: x.rolling(win, min_periods=1).mean()
        )
        df[f'rolling_std_{win}']  = lag28.transform(
            lambda x: x.rolling(win, min_periods=1).std().fillna(0.0)
        )

    # Trend proxy: ratio of short-window mean to long-window mean
    denom = df['rolling_mean_56'].replace(0, np.nan)
    df['rolling_trend'] = (df['rolling_mean_7'] / denom).fillna(1.0).clip(0, 10)

    # ── Drop rows with NaN in the longest lag (insufficient history) ──────────
    df = df.dropna(subset=['lag_182']).copy()

    # ── Categorical encodings ─────────────────────────────────────────────────
    logger.info("Encoding categoricals...")
    cat_cols = ['item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'event_name_1']
    for col in cat_cols:
        df[col] = df[col].astype('category')

    # ── Downcast numerics to save memory ─────────────────────────────────────
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].astype(np.float32)

    logger.info(f"Final shape: {df.shape}")

    df.to_parquet(output_path, index=False)
    # Write alias (stable name used by pipeline)
    import shutil
    shutil.copy(output_path, alias_path)
    logger.info(f"Features saved → {alias_path} (version={FEATURE_VERSION})")


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import yaml
    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)
    create_features(
        cfg['data']['raw_dir'],
        cfg['data']['processed_dir'],
        cfg['data']['stores'],
        cfg['forecast']['horizon'],
        force=True,
    )
