"""
Train a Stage-1 SSM backbone and cache its weights.

Split out from run_mamba_ablation.py so the corrected backbone (Experiment G:
stride coprime with 7 + known-future covariates) can be trained once, on its
own, without also running the whole Stage-2 variant sweep.

Usage
-----
  uv run python scripts/train_stage1.py --config configs/exp_G_phasefix.yaml \
      --artifacts-dir artifacts/G --seed 42
  # quick design validation on a subset:
  uv run python scripts/train_stage1.py --config configs/exp_G_phasefix.yaml \
      --artifacts-dir artifacts/G_smoke --n-series 300 --epochs 15
  # another model family (stride study batch B):
  uv run python scripts/train_stage1.py --model lstm_global \
      --config configs/stride_s5_cov.yaml --origin O1 --artifacts-dir /tmp/lstm

--model picks the network (default mamba_global, the historical behaviour).
Outputs are named after it: <model>_weights.pt, <model>_forecasts.csv.
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hashlib
import json as _json
from scipy import sparse

from m5_baselines.data.hierarchy import store_processed_dir
from m5_baselines.data.splits import DEFAULT_ORIGIN, ORIGINS, rolling_origin_split
from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.models.all_level_forecast import build_all_level_history
from m5_baselines.models.future_covariates import SOURCE_COLS as FC_SOURCE_COLS
from m5_baselines.models.lstm_global import LSTMGlobalModel
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mlp_global import MLPGlobalModel
from m5_baselines.models.patchtst_global import PatchTSTGlobalModel
from m5_baselines.models.s4_global import S4GlobalModel
from m5_baselines.models.ssm_base import set_seed
from m5_baselines.provenance import git_sha, write_manifest
from run_mamba_ablation import _assert_forecasts_usable, _save_weights, _deep_merge


def distinct_aggregate_series(hist: pd.DataFrame, S, series_order) -> pd.DataFrame:
    """The aggregate nodes that are not byte-identical to some bottom series.

    In a single-store subset 6,098 of 6,131 aggregate rows duplicate a bottom
    row (levels 10/11/12 collapse, as do 4/6/8 and 5/7/9), leaving just 11
    genuinely distinct aggregates: Total, 3 categories, 7 departments.
    """
    H, all_ids, dates = build_all_level_history(hist, S, series_order)
    bottom = set(series_order['bottom'])
    pos = {s: i for i, s in enumerate(all_ids)}
    def _h(v):
        return hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
    bot_hashes = {_h(H[pos[b]]) for b in series_order['bottom']}
    seen, keep = set(), []
    for i, sid in enumerate(all_ids):
        if sid in bottom:
            continue
        k = _h(H[i])
        if k in bot_hashes or k in seen:
            continue
        seen.add(k)
        keep.append((sid, i))
    rows = []
    for sid, i in keep:
        rows.append(pd.DataFrame({'id': sid, 'date': dates, 'sales': H[i]}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    log.info(f'Distinct aggregate series: {len(keep)} -> {[k[0] for k in keep]}')
    return out


def oversample_aggregates(agg: pd.DataFrame, factor: int, calendar: pd.DataFrame) -> pd.DataFrame:
    """Replicate aggregate series under synthetic ids to raise their weight.

    Eleven series among 3,049 is 0.36% of the gradient signal, far too little
    for the network to learn aggregate dynamics.  Conditioning is off, so ids
    are only grouping keys and replicating under new ids is a clean way to
    reweight without touching the loss.
    """
    if agg.empty or factor <= 1:
        reps = [agg]
    else:
        reps = []
        for r in range(factor):
            d = agg.copy()
            d['id'] = d['id'] + f'__agg{r}'
            reps.append(d)
    out = pd.concat(reps, ignore_index=True)
    # calendar columns are date-constant, so a single date-keyed lookup serves
    # every synthetic series
    return out.merge(calendar, on='date', how='left')

# --model choices -> class.  Every entry is an SSMGlobalBase, so fit/predict,
# windowing, covariates and max_windows behave identically across families.
MODELS = {
    'mamba_global': MambaGlobalModel,
    's4_global':    S4GlobalModel,
    'lstm_global':  LSTMGlobalModel,
    'mlp_global':   MLPGlobalModel,
    'patchtst_global': PatchTSTGlobalModel,
}

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--model', default='mamba_global', choices=sorted(MODELS),
                    help='network family to train (default: mamba_global)')
    ap.add_argument('--base-config', default='configs/default.yaml')
    ap.add_argument('--artifacts-dir', default='artifacts/G')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-series', type=int, default=0, help='0 = all series')
    ap.add_argument('--epochs', type=int, default=0, help='0 = use config value')
    ap.add_argument('--origin', default=DEFAULT_ORIGIN, choices=sorted(ORIGINS),
                    help='rolling-origin test window (O3 = final, historical default)')
    ap.add_argument('--store', default='',
                    help='M5 store to run on instead of the config\'s (CA_1); needs '
                         'scripts/prepare_store.py to have built its data')
    ap.add_argument('--include-aggregates', action='store_true',
                    help='train on the distinct aggregate nodes too, so post-hoc '
                         'reconciliation has in-distribution aggregate base forecasts')
    ap.add_argument('--aggregate-oversample', type=int, default=31,
                    help='replication factor for aggregate series (~10%% of windows)')
    args = ap.parse_args()

    config = yaml.safe_load(open(args.base_config))
    if args.config != args.base_config:
        config = _deep_merge(config, yaml.safe_load(open(args.config)))
    if args.epochs:
        config.setdefault('models', {}).setdefault(args.model, {})['epochs'] = args.epochs

    if args.store:
        # Recorded in the manifests through the config, like any other setting.
        config['data']['stores'] = [args.store]
        config['data']['processed_dir'] = store_processed_dir(args.store)

    set_seed(args.seed)
    art = Path(args.artifacts_dir); art.mkdir(parents=True, exist_ok=True)
    proc = Path(config['data']['processed_dir'])
    horizon = int(config['forecast']['horizon'])

    log.info('Loading features …')
    f = pd.read_parquet(proc / 'features.parquet')
    f['date'] = pd.to_datetime(f['date'])
    stores = (sorted(f['store_id'].astype(str).unique()) if 'store_id' in f.columns
              else sorted(config['data'].get('stores', [])))
    if stores != sorted(config['data'].get('stores', [])):
        raise ValueError(f'{proc}/features.parquet holds {stores}, '
                         f"config says {config['data']['stores']}")
    if args.n_series:
        keep = sorted(f['id'].unique())[:args.n_series]
        f = f[f['id'].isin(keep)]
        log.info(f'Subset: {len(keep)} series')

    train_df, val_df, test_df, days = rolling_origin_split(f, horizon, args.origin)
    log.info(f'Origin {days.origin}: test d_{days.test_days[0]}-{days.test_days[-1]}')
    log.info(f'Split — train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}')
    # For scoring, matching run_pipeline: bottom-level train history only,
    # captured before any synthetic aggregate series are appended below.
    train_bottom = train_df[['id', 'date', 'sales', 'sell_price']].copy()

    n_bottom_series = train_df['id'].nunique()
    if args.include_aggregates:
        S = sparse.load_npz(proc / 'S_matrix.npz')
        series_order = _json.load(open(proc / 'series_ordering.json'))
        agg = distinct_aggregate_series(
            train_df[['id', 'date', 'sales']], S, series_order)
        cal_cols = [c for c in FC_SOURCE_COLS if c in train_df.columns]
        calendar = (train_df[['date'] + cal_cols]
                    .drop_duplicates(subset='date').reset_index(drop=True))
        agg = oversample_aggregates(agg, args.aggregate_oversample, calendar)
        keep_cols = [c for c in train_df.columns if c in agg.columns]
        train_df = pd.concat([train_df[keep_cols], agg[keep_cols]], ignore_index=True)
        n_agg = agg['id'].nunique()
        log.info(f'Aggregates: {n_agg} synthetic series '
                 f'(x{args.aggregate_oversample}) added to {n_bottom_series:,} bottom '
                 f'-> {100*n_agg/(n_agg+n_bottom_series):.1f}% of series')

    m = MODELS[args.model](config)
    log.info(f'model={args.model}  stride={m.stride}  sampling={m.sampling}  max_windows={m.max_windows}  future_covariates={m.future_cov_enabled}  '
             f'epochs={m.epochs}  phase_aligned={m.phase_aligned_predict}  '
             f'include_aggregates={args.include_aggregates}')

    t0 = time.time()
    m.fit(train_df, val_df=val_df)
    mins = (time.time() - t0) / 60
    log.info(f'Stage-1 training done in {mins:.1f} min')

    wt = art / f'{args.model}_weights.pt'
    _save_weights(m, wt)

    write_manifest(wt, seed=args.seed, config=config, variant=args.model,
                   stage='stage1-weights', origin=days.origin)

    log.info('Predicting …')
    preds = m.predict(test_df)
    _assert_forecasts_usable(preds, args.model)
    fc_path = art / f'{args.model}_forecasts.csv'
    preds.to_csv(fc_path, index=False)
    write_manifest(fc_path, seed=args.seed, config=config, variant=args.model,
                   stage='stage1', origin=days.origin)
    log.info(f'  Forecasts → {fc_path}  ({len(preds):,} rows, {preds.date.nunique()} dates)')

    # Score at THIS origin: scales and dollar weights from the origin's own
    # training history (bottom series only, aggregates excluded).
    score = {}
    if args.n_series:
        log.info('Subset run: skipping WRMSSE (S matrix covers the full store)')
    else:
        S_full = sparse.load_npz(proc / 'S_matrix.npz')
        order_full = _json.load(open(proc / 'series_ordering.json'))
        levels = _json.load(open(proc / 'hierarchy_levels.json'))
        r = compute_wrmsse(train_bottom, test_df[['id', 'date', 'sales']], preds,
                           S_full, order_full, levels)
        score = {'wrmsse': round(r['wrmsse'], 6), 'mean_rmsse': round(r['mean_rmsse'], 6),
                 'per_level': {k: round(v, 6) for k, v in r['per_level'].items()}}
        log.info(f'WRMSSE @ {days.origin} = {r["wrmsse"]:.5f}')

    # Weekly-phase check: the whole point of this configuration.
    act = test_df.groupby('date')['sales'].sum().sort_index()
    fc = preds.groupby('date')['point_forecast'].sum().sort_index()
    idx = act.index.intersection(fc.index)
    a, b = act[idx].values, fc[idx].values
    c0 = float(np.corrcoef(a, b)[0, 1])
    cb, kb = max(((float(np.corrcoef(a, np.roll(b, k))[0, 1]), k) for k in range(-6, 7)))
    log.info(f'PHASE CHECK  corr@0={c0:+.3f}  best={cb:+.3f} at shift {kb:+d}  (want shift 0)')

    # Written LAST: its presence is what marks a run complete (RESUME in
    # scripts/run_stride_study.sh skips cells that have one).
    summary_path = art / 'stage1_summary.json'
    json.dump({'model': args.model, 'seed': args.seed, 'stride': m.stride, **score,
               'git_sha': git_sha(), 'config': args.config,
               'include_aggregates': args.include_aggregates,
               'aggregate_oversample': args.aggregate_oversample if args.include_aggregates else 0,
               'future_covariates': m.future_cov_enabled,
               'epochs': m.epochs, 'n_series': int(f['id'].nunique()),
               'origin': days.origin,
               'store': ','.join(stores),
               'covariate_builder': m.future_cov_builder if m.future_cov_enabled else None,
               'device': str(m.device),
               'test_days': [days.test_days[0], days.test_days[-1]],
               'holdout_val': m.holdout_val,
               'sampling': m.sampling,
               'max_windows': m.max_windows,
               'n_windows': m.n_windows_,
               'n_windows_before_cap': m.n_windows_total_,
               'early_stopping': m.early_stop_enabled,
               'epochs_run': len(m.val_curve_) or m.epochs,
               'best_epoch': m.best_epoch_,
               'val_curve': [round(v, 6) for v in m.val_curve_],
               'train_minutes': round(mins, 2),
               'corr_shift0': round(c0, 4), 'best_shift': kb,
               # kb scans -6..6 over a 28-day window, so +4 and -3 are the same
               # weekly rotation; report it on {-3..3} too (review, 8 Dec).
               'best_shift_mod7': ((kb + 3) % 7) - 3,
               'corr_best': round(cb, 4)},
              open(summary_path, 'w'), indent=2)
    log.info(f'Summary → {summary_path}')


if __name__ == '__main__':
    main()
