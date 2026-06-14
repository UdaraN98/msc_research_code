"""
SSM Benchmark Script
====================
Trains S4, Mamba, and Mamba+DiffRecon models and produces a 7-model
comparison table against the existing 4 baselines.

Stages
------
  1. Load hierarchy, features, and temporal split (same logic as run_pipeline.py)
  2. Load the 4 completed baseline forecasts from disk (no retraining)
  3. Train S4Global, MambaGlobal, MambaDiffRecon
  4. Compute 12-level WRMSSE for all 7 models
  5. Diebold-Mariano pairwise significance tests (all 21 pairs)
  6. Write artifacts/ssm_benchmark_results.{csv,md} and artifacts/ssm_dm_tests.csv

Usage
-----
  uv run python scripts/run_ssm_benchmark.py
"""

import os
import sys
import json
import logging
import time
import traceback
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from m5_baselines.evaluation.metrics      import compute_wrmsse
from m5_baselines.evaluation.significance import diebold_mariano_test

from m5_baselines.models.s4_global     import S4GlobalModel
from m5_baselines.models.mamba_global  import MambaGlobalModel
from m5_baselines.models.mamba_recon   import MambaDiffReconModel

logging.basicConfig(
    level  = logging.INFO,
    format = '%(asctime)s  %(levelname)s  %(message)s',
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_series_df(df: pd.DataFrame) -> pd.DataFrame:
    """Extract ['id', 'date', 'sales'] and rename to ['id', 'date', 'sales']."""
    out = df[['id', 'date', 'sales']].copy()
    out['date'] = pd.to_datetime(out['date'])
    return out


def _run_dm_tests(model_preds: dict, test_bottom: pd.DataFrame) -> list:
    names   = list(model_preds.keys())
    dm_rows = []
    test_bottom = test_bottom.copy()
    test_bottom['date'] = pd.to_datetime(test_bottom['date'])

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, m2 = names[i], names[j]
            p1 = model_preds[m1].rename(columns={'point_forecast': 'pf1'})
            p2 = model_preds[m2].rename(columns={'point_forecast': 'pf2'})
            merged = (
                test_bottom[['id', 'date', 'sales']].rename(columns={'id': 'series_id'})
                .merge(p1[['series_id', 'date', 'pf1']], on=['series_id', 'date'], how='inner')
                .merge(p2[['series_id', 'date', 'pf2']], on=['series_id', 'date'], how='inner')
                .sort_values(['series_id', 'date'])
            )
            if merged.empty:
                log.warning(f"DM: no overlapping rows for {m1} vs {m2}")
                continue

            y  = merged['sales'].values.astype(float)
            f1 = merged['pf1'].values.astype(float)
            f2 = merged['pf2'].values.astype(float)
            dm_stat, p_val = diebold_mariano_test(y, f1, f2, h=28, loss='mse')
            # d = e1²-e2²; positive stat → m1 has higher loss → m2 better
            better = ('neither (p≥0.05)' if p_val >= 0.05
                      else (m2 if dm_stat > 0 else m1))
            dm_rows.append({
                'model_1': m1, 'model_2': m2,
                'DM_stat': round(dm_stat, 4), 'p_value': round(p_val, 4),
                'better':  better,
            })
            log.info(f"  DM {m1} vs {m2}: stat={dm_stat:.3f}  p={p_val:.4f}  → {better}")

    return dm_rows


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("SSM Benchmark Pipeline")
    log.info("=" * 60)

    with open("configs/default.yaml") as f:
        config = yaml.safe_load(f)

    proc    = Path(config['data']['processed_dir'])
    art     = Path(config['data']['artifacts_dir'])
    horizon = config['forecast']['horizon']
    art.mkdir(exist_ok=True)

    # ── Hierarchy ──────────────────────────────────────────────────────────────
    S_matrix = sparse.load_npz(proc / 'S_matrix.npz')
    with open(proc / 'series_ordering.json')  as f: order            = json.load(f)
    with open(proc / 'hierarchy_levels.json') as f: hierarchy_levels = json.load(f)

    # ── Feature load + temporal split (identical to run_pipeline.py) ──────────
    log.info("Loading cached features …")
    features_df = pd.read_parquet(proc / 'features.parquet')
    features_df['date'] = pd.to_datetime(features_df['date'])

    max_day   = int(features_df['d_int'].max())
    test_days = list(range(max_day - horizon + 1, max_day + 1))
    val_days  = list(range(max_day - 2 * horizon + 1, max_day - horizon + 1))

    test_df  = features_df[features_df['d_int'].isin(test_days)].copy()
    val_df   = features_df[features_df['d_int'].isin(val_days)].copy()
    train_df = features_df[~features_df['d_int'].isin(test_days + val_days)].copy()

    log.info(
        f"Split — train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,}"
    )
    log.info(
        f"Test period: {test_df['date'].min().date()} → {test_df['date'].max().date()}"
    )

    train_bottom = train_df[['id', 'date', 'sales', 'sell_price']].copy()
    test_bottom  = test_df[['id', 'date', 'sales']].copy()

    # Series-format DataFrames for SSM models (column names: id, date, sales)
    train_s = _to_series_df(train_df)
    val_s   = _to_series_df(val_df)

    log.info(
        f"train+val ends: {pd.concat([train_s, val_s])['date'].max().date()} "
        f"(test starts: {test_df['date'].min().date()})"
    )

    # ── 1. Load 4 completed baseline forecasts from disk ──────────────────────
    log.info("\n" + "─" * 55)
    log.info("Loading baseline forecasts from disk …")
    baseline_names = ['lightgbm', 'clustered_lstm', 'ets_mint', 'nbeats']
    model_preds    = {}
    runtimes       = {}

    for name in baseline_names:
        fc_path = art / f'{name}_forecasts.csv'
        if fc_path.exists():
            preds = pd.read_csv(fc_path, parse_dates=['date'])
            model_preds[name] = preds
            runtimes[name]    = None
            log.info(
                f"  {name}: loaded {len(preds):,} rows, "
                f"dates {preds['date'].min().date()}→{preds['date'].max().date()}"
            )
        else:
            log.warning(f"  {name}: {fc_path} not found — skipping.")

    # ── 2. Train SSM models ───────────────────────────────────────────────────
    ssm_models = {
        's4_global':    S4GlobalModel(config),
        'mamba_global': MambaGlobalModel(config),
        'mamba_recon':  MambaDiffReconModel(config),
    }

    for name, model in ssm_models.items():
        if not config['models'].get(name, {}).get('enabled', True):
            log.info(f"Skipping {name} (disabled in config)")
            continue

        log.info(f"\n{'─' * 55}")
        log.info(f"  Model: {name}")
        log.info(f"{'─' * 55}")
        t0 = time.perf_counter()

        try:
            if name == 'mamba_recon':
                # Pass S_matrix and series_order for the reconciliation stage
                model.fit(
                    train_s, val_df=val_s,
                    S_matrix=S_matrix, series_order=order,
                )
            else:
                # S4 and plain Mamba: concat train+val internally
                model.fit(train_s, val_df=val_s)

            preds = model.predict(test_df)
            preds['date'] = pd.to_datetime(preds['date'])

            elapsed = time.perf_counter() - t0
            runtimes[name] = round(elapsed, 1)

            if preds.empty:
                raise ValueError(f"{name} returned empty predictions.")

            fc_path = art / f'{name}_forecasts.csv'
            preds.to_csv(fc_path, index=False)
            log.info(f"  Forecasts → {fc_path}  ({elapsed:.1f}s)")
            model_preds[name] = preds

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            log.error(f"  {name} FAILED after {elapsed:.1f}s: {exc}")
            traceback.print_exc()

    # ── 3. WRMSSE for all models ───────────────────────────────────────────────
    log.info("\n" + "─" * 55)
    log.info("Computing WRMSSE …")
    results = []

    for name, preds in model_preds.items():
        preds['date'] = pd.to_datetime(preds['date'])
        try:
            wres = compute_wrmsse(
                train_bottom=train_bottom, test_bottom=test_bottom,
                pred_bottom=preds, S=S_matrix,
                series_order=order, hierarchy_levels=hierarchy_levels,
            )
            row = {
                'model':      name,
                'wrmsse':     round(wres['wrmsse'],     5),
                'mean_rmsse': round(wres['mean_rmsse'], 5),
                'runtime_s':  runtimes.get(name),
            }
            for lvl, val in sorted(wres['per_level'].items()):
                row[lvl] = round(val, 5)
            results.append(row)

            ps = wres['per_series'].copy()
            ps['model'] = name
            ps.to_csv(art / f'{name}_per_series_rmsse.csv', index=False)

            log.info(f"  {name:20s}  WRMSSE={row['wrmsse']}  mean_RMSSE={row['mean_rmsse']}")

        except Exception as exc:
            log.error(f"  WRMSSE failed for {name}: {exc}")
            traceback.print_exc()

    # ── 4. Diebold-Mariano tests ───────────────────────────────────────────────
    log.info("\n" + "─" * 55)
    log.info("Running Diebold-Mariano pairwise tests …")
    dm_rows = _run_dm_tests(model_preds, test_bottom)

    if dm_rows:
        pd.DataFrame(dm_rows).to_csv(art / 'ssm_dm_tests.csv', index=False)
        log.info(f"  Saved → {art}/ssm_dm_tests.csv")

    # ── 5. Combined benchmark table ────────────────────────────────────────────
    if not results:
        log.warning("No results to write.")
        return

    results_df = pd.DataFrame(results)
    level_cols = sorted(
        [c for c in results_df.columns if c.startswith('Level_')],
        key=lambda s: int(s.split('_')[1]),
    )
    ordered = ['model', 'wrmsse', 'mean_rmsse'] + level_cols + ['runtime_s']
    results_df = results_df.reindex(columns=ordered)
    results_df.to_csv(art / 'ssm_benchmark_results.csv', index=False)

    stores = config['data']['stores']
    md_table = results_df.to_markdown(index=False)
    with open(art / 'ssm_benchmark_results.md', 'w') as f:
        f.write("# M5 SSM Benchmark — 7 Models\n\n")
        f.write(f"Stores: `{stores}`  |  Horizon: {horizon}d  |  "
                f"{len(order['bottom']):,} bottom-level series\n\n")
        f.write("## Models\n\n")
        f.write("| Tag | Description |\n|---|---|\n")
        f.write("| lightgbm       | LightGBM global (Tweedie, Kaggle 1st-place params) |\n")
        f.write("| clustered_lstm | LSTM per dept_id cluster (7 models) |\n")
        f.write("| ets_mint       | ETS per-series + MinTrace-WLS reconciliation |\n")
        f.write("| nbeats         | N-BEATS Interpretable (neuralforecast) |\n")
        f.write("| s4_global      | S4D-Real global (FFT conv kernel) |\n")
        f.write("| mamba_global   | Mamba global (selective scan) |\n")
        f.write("| mamba_recon    | Mamba + differentiable hierarchical reconciliation |\n\n")
        f.write("## Per-Level WRMSSE (official M5 formula, dollar-weighted)\n\n")
        f.write(md_table + "\n\n")
        if dm_rows:
            f.write("## Diebold-Mariano Pairwise Tests (all 21 pairs)\n\n")
            f.write(pd.DataFrame(dm_rows).to_markdown(index=False) + "\n\n")
        f.write("## Notes\n\n")
        f.write("- WRMSSE = mean of 12 per-level weighted RMSSEs (official M5 formula).\n")
        f.write("- Dollar-sales weights recomputed within the CA_1 subset.\n")
        f.write("- S4D and Mamba: global models trained on all 3,049 series; "
                "sliding windows stride=7, SEQ_LEN=56.\n")
        f.write("- mamba_recon: pre-trained with MSE, then fine-tuned with "
                "∂(S @ ŷ_bottom) reconciliation loss.\n")
        f.write("- SSM inference: standard base forecasts; no post-hoc reconciliation applied.\n")
        f.write("- DM test: d = e1² - e2²; positive stat → model_1 has higher loss → model_2 better.\n")

    log.info("\n" + "=" * 60)
    log.info("Benchmark:\n" + md_table)
    log.info("=" * 60)
    log.info(f"Saved → {art}/ssm_benchmark_results.{{csv,md}}")
    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()
