"""
M5 Hierarchical Forecasting Baselines — End-to-End Pipeline

Stages
------
  1. Download / verify raw data
  2. Build subset hierarchy (S matrix + series ordering)
  3. Engineer features (Kaggle-informed feature set)
  4. Train & evaluate baseline models
  5. Write per-level WRMSSE / RMSSE benchmark table (CSV + Markdown)
  6. Diebold-Mariano significance tests between pairs of models

Extension points for future SSM work are marked with TODO comments.

Cache behaviour
---------------
  The features parquet is cached; delete data/processed/features.parquet to
  force a full feature rebuild after changing engineering.py.
"""

import os
import sys
import json
import logging
import time
import traceback
from pathlib import Path

# Must be set BEFORE importing lightgbm or torch
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from m5_baselines.data.download   import download_m5_data
from m5_baselines.data.hierarchy  import prepare_hierarchy
from m5_baselines.data.splits     import DEFAULT_ORIGIN, ORIGINS, rolling_origin_split
from m5_baselines.features.engineering import create_features
from m5_baselines.evaluation.metrics   import compute_wrmsse
from m5_baselines.evaluation.significance import diebold_mariano_test

from m5_baselines.models.ets_mint       import ETSMinTModel
from m5_baselines.models.lightgbm_global import LightGBMGlobalModel
from m5_baselines.models.clustered_lstm import ClusteredLSTMModel
from m5_baselines.models.nbeats         import NBEATSModel

# TODO: Import SSM / Mamba models here, e.g.:
# from m5_baselines.models.mamba import MambaSSMModel

logging.basicConfig(
    level  = logging.INFO,
    format = '%(asctime)s  %(name)s  %(levelname)s  %(message)s',
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _set_seed(seed: int):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    logger.info(f"Random seed: {seed}")


def _to_series_df(df: pd.DataFrame) -> pd.DataFrame:
    """Extract minimal ['unique_id', 'ds', 'y'] DataFrame for neural/ETS models."""
    out = (
        df[['id', 'date', 'sales']]
        .rename(columns={'id': 'unique_id', 'date': 'ds', 'sales': 'y'})
        .copy()
    )
    out['ds'] = pd.to_datetime(out['ds'])
    return out


def _dm_table(model_preds: dict, test_bottom: pd.DataFrame, artifact_dir: Path) -> None:
    """
    Compute pairwise Diebold-Mariano tests.
    Aggregates per-series errors into a flat array for the DM statistic.
    """
    model_names = list(model_preds.keys())
    if len(model_names) < 2:
        return

    # Build ground-truth vector aligned to each model's prediction order
    rows_dmt = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            p1 = model_preds[m1].rename(columns={'point_forecast': 'pf1'})
            p2 = model_preds[m2].rename(columns={'point_forecast': 'pf2'})
            merged = (
                test_bottom[['id', 'date', 'sales']]
                .rename(columns={'id': 'series_id'})
                .merge(p1[['series_id', 'date', 'pf1']], on=['series_id', 'date'], how='inner')
                .merge(p2[['series_id', 'date', 'pf2']], on=['series_id', 'date'], how='inner')
                .sort_values(['series_id', 'date'])
            )
            if merged.empty:
                continue
            y  = merged['sales'].values.astype(float)
            f1 = merged['pf1'].values.astype(float)
            f2 = merged['pf2'].values.astype(float)
            dm_stat, p_val = diebold_mariano_test(y, f1, f2, h=28, loss='mse')
            # d = e1^2 - e2^2; positive stat → m1 has higher loss → m2 is better
            better = ('neither (p≥0.05)' if p_val >= 0.05
                      else (m2 if dm_stat > 0 else m1))
            rows_dmt.append({
                'model_1': m1, 'model_2': m2,
                'DM_stat': round(dm_stat, 4), 'p_value': round(p_val, 4),
                'better':  better,
            })

    if rows_dmt:
        dmt_df = pd.DataFrame(rows_dmt)
        dmt_df.to_csv(artifact_dir / 'dm_tests.csv', index=False)
        logger.info("Diebold-Mariano tests:\n" + dmt_df.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("M5 Baselines Pipeline")
    logger.info("=" * 60)

    import argparse
    ap = argparse.ArgumentParser(description='M5 baseline pipeline')
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--origin', default=None, choices=sorted(ORIGINS),
                    help='rolling-origin test window; overrides evaluation.origin')
    ap.add_argument('--seed', type=int, default=None, help='overrides config seed')
    ap.add_argument('--artifacts-dir', default=None,
                    help='default: artifacts/ for the historical O3/seed-42 run, '
                         'else artifacts/origins/{origin}/seed_{seed}')
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.origin:
        config.setdefault('evaluation', {})['origin'] = args.origin
    if args.seed is not None:
        config['seed'] = args.seed
    origin = config.get('evaluation', {}).get('origin', DEFAULT_ORIGIN)
    seed = config.get('seed', 42)

    _set_seed(seed)

    raw_dir       = config['data']['raw_dir']
    processed_dir = config['data']['processed_dir']
    if args.artifacts_dir:
        artifact_dir = Path(args.artifacts_dir)
    elif origin == DEFAULT_ORIGIN and seed == 42:
        artifact_dir = Path(config['data'].get('artifacts_dir', 'artifacts'))
    else:
        # Never let a development-origin or extra-seed run overwrite the
        # historical artefacts in artifacts/.
        artifact_dir = Path('artifacts') / 'origins' / origin / f'seed_{seed}'
    config['data']['artifacts_dir'] = str(artifact_dir)
    stores        = config['data']['stores']
    horizon       = config['forecast']['horizon']

    artifact_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Download ──────────────────────────────────────────────────────────
    try:
        download_m5_data(config['data']['competition'], raw_dir)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        logger.error("Pipeline aborted: configure ~/.kaggle/kaggle.json and retry.")
        return

    # ── 2. Hierarchy ─────────────────────────────────────────────────────────
    try:
        prepare_hierarchy(raw_dir, processed_dir, stores)
    except Exception:
        logger.error("Hierarchy build failed.")
        traceback.print_exc(); return

    # ── 3. Features ──────────────────────────────────────────────────────────
    try:
        create_features(raw_dir, processed_dir, stores, horizon)
    except Exception:
        logger.error("Feature engineering failed.")
        traceback.print_exc(); return

    # ── 4. Load artifacts ─────────────────────────────────────────────────────
    logger.info("Loading processed artefacts...")
    features_df = pd.read_parquet(Path(processed_dir) / "features.parquet")
    S_matrix    = sparse.load_npz(Path(processed_dir) / "S_matrix.npz")

    with open(Path(processed_dir) / "series_ordering.json") as f:
        order = json.load(f)
    with open(Path(processed_dir) / "hierarchy_levels.json") as f:
        hierarchy_levels = json.load(f)

    # S_df for ETS+MinT (dense DataFrame: unique_id + one col per bottom series)
    S_df = pd.DataFrame(S_matrix.toarray(), columns=order['bottom'])
    S_df.insert(0, 'unique_id', order['all'])

    # ── 5. Temporal split (no shuffle, no leakage) ───────────────────────────
    # Rolling origin: evaluation.origin (O1/O2 development, O3 final = default,
    # identical to the historical split). See m5_baselines/data/splits.py.
    train_df, val_df, test_df, days = rolling_origin_split(features_df, horizon, origin)

    logger.info(f"Origin {days.origin}: test d_{days.test_days[0]}-{days.test_days[-1]}")
    logger.info(f"Split — train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,} rows")

    # Ensure date dtype is consistent (string → datetime)
    for df in (train_df, val_df, test_df):
        df['date'] = pd.to_datetime(df['date'])

    # Slim DataFrames for WRMSSE evaluation
    train_bottom = train_df[['id', 'date', 'sales', 'sell_price']].copy()
    test_bottom  = test_df[['id', 'date', 'sales']].copy()

    # Neural / ETS series format (unique_id, ds, y)
    train_y_df = _to_series_df(train_df)
    val_y_df   = _to_series_df(val_df)

    # ── 6. Model registry ─────────────────────────────────────────────────────
    model_registry = {
        'ets_mint':       ETSMinTModel(config),
        'lightgbm':       LightGBMGlobalModel(config),
        'clustered_lstm': ClusteredLSTMModel(config),
        'nbeats':         NBEATSModel(config),
        # TODO: 'mamba_ssm': MambaSSMModel(config),
    }

    results      = []
    model_preds  = {}   # name → pred_df  (used for DM tests)

    for name, model in model_registry.items():
        if not config['models'].get(name, {}).get('enabled', True):
            logger.info(f"Skipping {name} (disabled in config)")
            continue

        logger.info(f"\n{'─'*55}")
        logger.info(f"  Model: {name}")
        logger.info(f"{'─'*55}")
        t0 = time.perf_counter()

        try:
            # ── Fit ──────────────────────────────────────────────────────────
            if name == 'ets_mint':
                # ETS forecasts h steps ahead from end of its training data;
                # pass train+val so the forecast covers the test period.
                train_val_y = pd.concat([train_y_df, val_y_df]).sort_values(
                    ['unique_id', 'ds'])
                model.fit(train_val_y, S_df=S_df)
                preds = model.predict()

            elif name == 'lightgbm':
                model.fit(train_df, val_df)
                preds = model.predict(test_df)

            elif name == 'clustered_lstm':
                model.fit(train_df, val_df)
                preds = model.predict(test_df)

            elif name == 'nbeats':
                model.fit(train_y_df, val_df=val_y_df)
                preds = model.predict()

            else:
                # TODO: Generic fit/predict for future SSM models
                # SSM models receive the S matrix for differentiable reconciliation:
                #   model.fit(train_y_df, S_matrix=S_matrix, val_df=val_y_df)
                model.fit(train_y_df, val_df=val_y_df)
                preds = model.predict()

            elapsed = time.perf_counter() - t0

            if preds is None or preds.empty:
                raise ValueError(f"{name} returned empty predictions.")

            # Normalise date type
            preds['date'] = pd.to_datetime(preds['date'])

            # ── Save forecasts ────────────────────────────────────────────────
            fc_path = artifact_dir / f"{name}_forecasts.csv"
            preds.to_csv(fc_path, index=False)
            logger.info(f"Forecasts → {fc_path}")

            # ── WRMSSE evaluation ─────────────────────────────────────────────
            wrmsse_result = compute_wrmsse(
                train_bottom   = train_bottom,
                test_bottom    = test_bottom,
                pred_bottom    = preds,
                S              = S_matrix,
                series_order   = order,
                hierarchy_levels = hierarchy_levels,
            )

            row = {
                'model':      name,
                'wrmsse':     round(wrmsse_result['wrmsse'], 5),
                'mean_rmsse': round(wrmsse_result['mean_rmsse'], 5),
                'runtime_s':  round(elapsed, 1),
            }
            # Add per-level columns
            for lvl, val in sorted(wrmsse_result['per_level'].items()):
                row[lvl] = round(val, 5)

            results.append(row)
            model_preds[name] = preds.copy()

            # Save per-series RMSSE
            per_series = wrmsse_result['per_series']
            per_series['model'] = name
            per_series.to_csv(artifact_dir / f"{name}_per_series_rmsse.csv", index=False)

            logger.info(f"  WRMSSE={row['wrmsse']}  mean_RMSSE={row['mean_rmsse']}  t={elapsed:.1f}s")

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.error(f"  {name} FAILED after {elapsed:.1f}s: {exc}")
            traceback.print_exc()

    # ── 7. DM Tests ───────────────────────────────────────────────────────────
    if len(model_preds) >= 2:
        logger.info("\nRunning Diebold-Mariano significance tests...")
        _dm_table(model_preds, test_bottom, artifact_dir)

    # ── 8. Benchmark table ────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    if results:
        results_df = pd.DataFrame(results)

        # Reorder: model, wrmsse, mean_rmsse, per-level cols, runtime
        level_cols = sorted([c for c in results_df.columns
                             if c.startswith('Level_')],
                            key=lambda s: int(s.split('_')[1]))
        ordered_cols = ['model', 'wrmsse', 'mean_rmsse'] + level_cols + ['runtime_s']
        results_df = results_df.reindex(columns=ordered_cols)

        results_df.to_csv(artifact_dir / "benchmark_results.csv", index=False)

        md_table = results_df.to_markdown(index=False)
        with open(artifact_dir / "benchmark_results.md", "w") as f:
            f.write("# M5 Baselines Benchmark\n\n")
            f.write(f"Stores: `{stores}`  |  Horizon: {horizon}d\n\n")
            f.write("## Overall WRMSSE\n\n")
            f.write(md_table + "\n\n")
            f.write("## Notes\n\n")
            f.write("- WRMSSE = mean of 12 per-level weighted RMSSEs (official M5 formula).\n")
            f.write("- Dollar-sales weights computed from last 28 training days within this subset.\n")
            f.write("- Weights are NOT comparable to full M5 competition leaderboard numbers "
                    "(subset only).\n")
            f.write("- See `dm_tests.csv` for Diebold-Mariano pairwise significance tests.\n")

        logger.info("Benchmark results:\n" + md_table)
        logger.info(f"Saved → {artifact_dir / 'benchmark_results.csv'} & .md")
    else:
        logger.warning("No models completed — no results to report.")

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
