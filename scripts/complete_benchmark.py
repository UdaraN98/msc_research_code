"""
Completes the 4-model benchmark.

- Loads LightGBM and Clustered-LSTM forecasts from disk (correct, no date bug).
- Re-trains ETS+MinT on train+val so it forecasts the test period.
- Trains N-BEATS on train+val (with start_padding_enabled=True for short series).
- Computes WRMSSE for all 4 models, runs DM tests, writes benchmark table.
"""

import os, sys, json, logging, time, traceback
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from scipy import sparse

from m5_baselines.evaluation.metrics      import compute_wrmsse
from m5_baselines.evaluation.significance import diebold_mariano_test
from m5_baselines.models.nbeats           import NBEATSModel

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)


def to_series_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['id','date','sales']].rename(
        columns={'id':'unique_id','date':'ds','sales':'y'}).copy()
    out['ds'] = pd.to_datetime(out['ds'])
    return out


def main():
    with open("configs/default.yaml") as f:
        config = yaml.safe_load(f)

    proc    = Path(config['data']['processed_dir'])
    art     = Path(config['data']['artifacts_dir'])
    horizon = config['forecast']['horizon']
    art.mkdir(exist_ok=True)

    # ── Hierarchy ──────────────────────────────────────────────────────────────
    S_matrix = sparse.load_npz(proc / 'S_matrix.npz')
    with open(proc / 'series_ordering.json')  as f: order  = json.load(f)
    with open(proc / 'hierarchy_levels.json') as f: hierarchy_levels = json.load(f)

    S_df = pd.DataFrame(S_matrix.toarray(), columns=order['bottom'])
    S_df.insert(0, 'unique_id', order['all'])

    # ── Feature load + temporal split ─────────────────────────────────────────
    log.info("Loading cached features...")
    features_df = pd.read_parquet(proc / 'features.parquet')
    features_df['date'] = pd.to_datetime(features_df['date'])

    max_day   = int(features_df['d_int'].max())
    test_days = list(range(max_day - horizon + 1, max_day + 1))
    val_days  = list(range(max_day - 2 * horizon + 1, max_day - horizon + 1))

    test_df  = features_df[features_df['d_int'].isin(test_days)].copy()
    val_df   = features_df[features_df['d_int'].isin(val_days)].copy()
    train_df = features_df[~features_df['d_int'].isin(test_days + val_days)].copy()
    log.info(f"Split — train:{len(train_df):,}  val:{len(val_df):,}  test:{len(test_df):,}")
    log.info(f"Test period: {test_df['date'].min().date()} → {test_df['date'].max().date()}")

    train_bottom = train_df[['id','date','sales','sell_price']].copy()
    test_bottom  = test_df[['id','date','sales']].copy()

    train_y_df = to_series_df(train_df)
    val_y_df   = to_series_df(val_df)

    # Combined train+val used by models that forecast h steps from their data end
    train_val_y = (pd.concat([train_y_df, val_y_df])
                   .sort_values(['unique_id','ds'])
                   .reset_index(drop=True))
    log.info(f"train+val ends: {train_val_y['ds'].max().date()} "
             f"(test starts: {test_df['date'].min().date()})")

    model_preds = {}  # name → forecast DataFrame
    runtimes    = {}

    # ── 1. Load completed models from disk (correct dates) ────────────────────
    # ETS was retrained with train+val fix (2026-06-06 21:46); forecasts correct.
    for name in ['lightgbm', 'clustered_lstm', 'ets_mint']:
        fc_path = art / f'{name}_forecasts.csv'
        if fc_path.exists():
            preds = pd.read_csv(fc_path, parse_dates=['date'])
            log.info(f"Loaded {name} from disk: {len(preds):,} rows, "
                     f"dates {preds['date'].min().date()}→{preds['date'].max().date()}")
            model_preds[name] = preds
            runtimes[name]    = None
        else:
            log.warning(f"{fc_path} missing — {name} will be skipped.")

    # ── 3. Train N-BEATS (train+val, start_padding_enabled=True) ──────────────
    log.info("\n--- N-BEATS / N-HiTS ---")
    t0 = time.perf_counter()
    try:
        nbeats = NBEATSModel(config)
        # NBEATSModel.fit() now concats train+val internally when val_df is passed
        nbeats.fit(train_y_df, val_df=val_y_df)
        nbeats_preds = nbeats.predict()
        runtimes['nbeats'] = round(time.perf_counter() - t0, 1)
        nbeats_preds['date'] = pd.to_datetime(nbeats_preds['date'])
        nbeats_preds.to_csv(art / 'nbeats_forecasts.csv', index=False)
        log.info(f"N-BEATS done ({runtimes['nbeats']:.0f}s): {len(nbeats_preds):,} rows, "
                 f"dates {nbeats_preds['date'].min().date()}→{nbeats_preds['date'].max().date()}")
        model_preds['nbeats'] = nbeats_preds
    except Exception as exc:
        log.error(f"N-BEATS failed: {exc}")
        traceback.print_exc()

    # ── 4. WRMSSE for all models ───────────────────────────────────────────────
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
                'wrmsse':     round(wres['wrmsse'], 5),
                'mean_rmsse': round(wres['mean_rmsse'], 5),
                'runtime_s':  runtimes.get(name),
            }
            for lvl, val in sorted(wres['per_level'].items()):
                row[lvl] = round(val, 5)
            results.append(row)

            ps = wres['per_series'].copy()
            ps['model'] = name
            ps.to_csv(art / f'{name}_per_series_rmsse.csv', index=False)
            log.info(f"{name:20s}  WRMSSE={row['wrmsse']}  mean_RMSSE={row['mean_rmsse']}")
        except Exception as exc:
            log.error(f"WRMSSE failed for {name}: {exc}")
            traceback.print_exc()

    # ── 5. DM tests ───────────────────────────────────────────────────────────
    names = list(model_preds.keys())
    dm_rows = []
    test_bottom['date'] = pd.to_datetime(test_bottom['date'])
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, m2 = names[i], names[j]
            p1 = model_preds[m1].rename(columns={'point_forecast': 'pf1'})
            p2 = model_preds[m2].rename(columns={'point_forecast': 'pf2'})
            merged = (
                test_bottom[['id','date','sales']].rename(columns={'id':'series_id'})
                .merge(p1[['series_id','date','pf1']], on=['series_id','date'], how='inner')
                .merge(p2[['series_id','date','pf2']], on=['series_id','date'], how='inner')
                .sort_values(['series_id','date'])
            )
            if merged.empty:
                log.warning(f"DM: no overlapping rows for {m1} vs {m2}")
                continue
            y  = merged['sales'].values.astype(float)
            f1 = merged['pf1'].values.astype(float)
            f2 = merged['pf2'].values.astype(float)
            dm_stat, p_val = diebold_mariano_test(y, f1, f2, h=28, loss='mse')
            # d = e1^2 - e2^2; positive stat → m1 has higher loss → m2 is better
            better = ('neither (p≥0.05)' if p_val >= 0.05
                      else (m2 if dm_stat > 0 else m1))
            dm_rows.append({'model_1': m1, 'model_2': m2,
                            'DM_stat': round(dm_stat, 4), 'p_value': round(p_val, 4),
                            'better':  better})
            log.info(f"DM {m1} vs {m2}: stat={dm_stat:.3f}  p={p_val:.4f}  better={better}")

    if dm_rows:
        pd.DataFrame(dm_rows).to_csv(art / 'dm_tests.csv', index=False)
        log.info("dm_tests.csv written.")

    # ── 6. Final benchmark table ───────────────────────────────────────────────
    if not results:
        log.warning("No results — nothing to write.")
        return

    results_df = pd.DataFrame(results)
    level_cols = sorted([c for c in results_df.columns if c.startswith('Level_')],
                        key=lambda s: int(s.split('_')[1]))   # numeric order
    ordered    = ['model','wrmsse','mean_rmsse'] + level_cols + ['runtime_s']
    results_df = results_df.reindex(columns=ordered)
    results_df.to_csv(art / 'benchmark_results.csv', index=False)

    md_table = results_df.to_markdown(index=False)
    stores = config['data']['stores']
    with open(art / 'benchmark_results.md', 'w') as f:
        f.write("# M5 Baselines Benchmark\n\n")
        f.write(f"Stores: `{stores}`  |  Horizon: {horizon}d  |  "
                f"{len(order['bottom']):,} bottom-level series\n\n")
        f.write("## Per-Level WRMSSE (official M5 formula, dollar-weighted)\n\n")
        f.write(md_table + "\n\n")
        if dm_rows:
            f.write("## Diebold-Mariano Pairwise Tests\n\n")
            f.write(pd.DataFrame(dm_rows).to_markdown(index=False) + "\n\n")
        f.write("## Notes\n\n")
        f.write("- WRMSSE = mean of 12 per-level weighted RMSSEs (official M5 formula).\n")
        f.write("- Dollar-sales weights recomputed within the CA_1 subset "
                "(not comparable to full M5 leaderboard).\n")
        f.write("- ETS+MinT: per-series Holt-Winters (seasonal_periods=7) + MinTrace-WLS reconciliation.\n")
        f.write("- LightGBM: tweedie loss, num_leaves=128, 700 rounds (Kaggle 1st-place hyperparams).\n")
        f.write("- N-BEATS: interpretable stacks (trend+seasonality) with start_padding for short series.\n")
        f.write("- See `series_ordering.json` for the canonical series order reused by SSM/Mamba models.\n")

    log.info("\n" + "=" * 60)
    log.info("Benchmark:\n" + md_table)
    log.info("=" * 60)
    log.info(f"Saved → {art}/benchmark_results.{{csv,md}}")


if __name__ == "__main__":
    main()
