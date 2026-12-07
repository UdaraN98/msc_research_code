"""
Stride study, second dataset: one Stage-1 run on hourly electricity (P = 24).

The electricity counterpart of scripts/train_stage1.py: same model families,
same SSMGlobalBase training loop, same output files, so
scripts/run_stride_study.sh (DATASET=electricity) drives both.

Data: m5_baselines/data/electricity.py (UCI ElectricityLoadDiagrams20112014,
hourly sums, 2012-2014, N clients drawn with a fixed data seed).  Origins
O1/O2 (dev) and O3 (sealed) are the test days Tue 2014-11-18 / 11-25 / 12-02,
H = 24 h.

Issue-hour evaluation
---------------------
The model is trained ONCE per run.  It then issues a 24-hour-ahead forecast
from every hour h = 0..23 of the test day (SSMGlobalBase.predict_at): the
context for h ends at test_start + h and includes the test-day actuals
already observed by then; the target is [test_start + h, test_start + h + 24).
Scoring every issue hour (as Saleem et al. 2026 do) is what shows partial
aliasing: a stride with g = gcd(s, 24) trains 24/g phases, and only issue
hours on untrained phases are rotated (by expected_offset).  Seasonal naive is
scored on the same issue hours and targets (the 24 h before each issue time).

Usage
-----
  .venv/bin/python scripts/train_electricity.py --model lstm_global \
      --config configs/elec_stride_s24_cov.yaml --origin O1 --seed 42 \
      --artifacts-dir /tmp/elec_smoke --n-series 5 --epochs 1

Outputs (in --artifacts-dir):
  <model>_weights.pt, <model>_forecasts.csv (series_id, issue_time, date,
  step, point_forecast; + manifests), issue_hours.csv (the per-issue-hour
  table), and stage1_summary.json, written LAST — its presence marks the run
  complete.

Metrics (m5_baselines/evaluation/flat_metrics.py): mean RMSSE over clients
(scaled by the in-sample one-step naive error on train) and pooled MAE
relative to seasonal naive, both pooled over all 24 issue hours.  Per issue
hour (issue_hours.csv, and `issue_hour_table` in the summary): those two,
expected_offset(stride, 24, 56, issue_end), whether the issue phase is
trained, and the phase fingerprint (best_shift) of the all-client total.
Aggregates: error on trained vs untrained issue phases and the fraction of
issue hours whose best_shift matches the predicted offset.  The top-level
best_shift / corr_* / expected_offset are issue hour 0 (midnight), the single
forecast earlier summaries carried.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_baselines.data.electricity import (
    CLIENT_SEED, DEFAULT_N_CLIENTS, PERIOD, load_electricity, split_electricity,
)
from m5_baselines.data.splits import DEFAULT_ORIGIN, ORIGINS
from m5_baselines.evaluation.flat_metrics import issue_rows, scores_from_rows
from m5_baselines.models.ssm_base import SEQ_LEN, set_seed
from m5_baselines.phase_lock import (expected_offset, phase_fingerprint,
                                     shift_matches_offset, trained_phases)
from m5_baselines.provenance import git_sha, write_manifest
from run_mamba_ablation import _assert_forecasts_usable, _deep_merge, _save_weights
from train_stage1 import MODELS

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)


def phase_check(test: pd.DataFrame, preds: pd.DataFrame, period: int = PERIOD) -> dict:
    """phase_fingerprint of the all-client hourly total, forecast vs actual."""
    act = test.groupby('date')['sales'].sum().sort_index()
    fc = preds.groupby('date')['point_forecast'].sum().sort_index()
    idx = act.index.intersection(fc.index)
    return phase_fingerprint(act[idx].to_numpy(), fc[idx].to_numpy(), period)


def _r(v, nd=6):
    """Round floats for the JSON summary; numpy scalars become Python ones."""
    if hasattr(v, 'item'):
        v = v.item()
    return round(v, nd) if isinstance(v, float) else v


def issue_hour_eval(train_df: pd.DataFrame, actuals: pd.DataFrame, preds: pd.DataFrame,
                    stride: int, test_start_t: int, period: int = PERIOD):
    """Score predict_at output per issue hour and pooled over issue hours.

    actuals      : every known row (train + val + test window): id, date, sales.
    test_start_t : hour index t of the first issue time.  Issue hour h's
                   context ends (exclusive) at t = test_start_t + h, the index
                   expected_offset and the trained-phase test are taken at.
    Returns (table: one row per issue hour, aggregates: dict).
    """
    rows = issue_rows(actuals, preds, period)
    issues = [pd.Timestamp(x) for x in sorted(rows['issue_time'].unique())]
    tp = set(trained_phases(stride, period, SEQ_LEN))
    table = []
    for tau in issues:
        h = int((tau - issues[0]) / pd.Timedelta(hours=1))
        end = test_start_t + h
        off = expected_offset(stride, period, SEQ_LEN, end)
        r = rows[rows['issue_time'] == tau]
        sc = scores_from_rows(train_df, r)
        tot = r.groupby('date')[['y', 'f']].sum().sort_index()
        ph = phase_fingerprint(tot['y'].to_numpy(), tot['f'].to_numpy(), period)
        table.append({
            'issue_hour': h, 'issue_time': str(tau), 'issue_end_t': end,
            'phase': end % period, 'trained': (end % period) in tp,
            'expected_offset': off,
            'mean_rmsse': sc['mean_rmsse'], 'mae_rel_snaive': sc['mae_rel_snaive'],
            'snaive_mean_rmsse': sc['snaive_mean_rmsse'],
            'corr_shift0': ph['corr_shift0'], 'best_shift': ph['best_shift'],
            'corr_best': ph['corr_best'],
            'shift_matches_offset': shift_matches_offset(ph['best_shift'], off, period),
        })
    table = pd.DataFrame(table)
    trained_taus = {pd.Timestamp(t) for t in table.loc[table['trained'], 'issue_time']}
    is_tr = rows['issue_time'].isin(trained_taus)

    def part(mask, tag):
        if not mask.any():
            return {f'mean_rmsse_{tag}': None, f'mae_rel_snaive_{tag}': None}
        sc = scores_from_rows(train_df, rows[mask])
        return {f'mean_rmsse_{tag}': sc['mean_rmsse'],
                f'mae_rel_snaive_{tag}': sc['mae_rel_snaive']}

    def frac(mask):
        return float(table.loc[mask, 'shift_matches_offset'].mean()) if mask.any() else None

    agg = {
        **scores_from_rows(train_df, rows),          # pooled over all issue hours
        **part(is_tr, 'trained'), **part(~is_tr, 'untrained'),
        'n_issue_hours': len(table),
        'n_trained_issue_hours': int(table['trained'].sum()),
        'shift_match_frac': frac(table['trained'] | ~table['trained']),
        'shift_match_frac_trained': frac(table['trained']),
        'shift_match_frac_untrained': frac(~table['trained']),
    }
    return table, agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', default='mamba_global', choices=sorted(MODELS))
    ap.add_argument('--base-config', default='configs/default.yaml')
    ap.add_argument('--artifacts-dir', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-series', type=int, default=DEFAULT_N_CLIENTS,
                    help=f'clients to draw (default {DEFAULT_N_CLIENTS}; 0 = all kept)')
    ap.add_argument('--epochs', type=int, default=0, help='0 = use config value')
    ap.add_argument('--origin', default=DEFAULT_ORIGIN, choices=sorted(ORIGINS),
                    help='rolling-origin test day (O3 = final, sealed)')
    args = ap.parse_args(argv)

    config = yaml.safe_load(open(args.base_config))
    if args.config != args.base_config:
        config = _deep_merge(config, yaml.safe_load(open(args.config)))
    if args.epochs:
        config.setdefault('models', {}).setdefault(args.model, {})['epochs'] = args.epochs
    horizon = int(config['forecast']['horizon'])
    if horizon != PERIOD:
        raise ValueError(f'electricity runs use forecast.horizon = {PERIOD}, got {horizon}; '
                         'pass an elec_stride_* config')

    set_seed(args.seed)
    art = Path(args.artifacts_dir); art.mkdir(parents=True, exist_ok=True)

    log.info('Loading electricity …')
    f = load_electricity(n_clients=args.n_series)
    clients = sorted(f['id'].unique())
    train_df, val_df, test_df, sp = split_electricity(f, args.origin, horizon)
    log.info(f'{len(clients)} clients (data seed {CLIENT_SEED})')
    log.info(f'Origin {sp.origin}: train ..{sp.train_end} | val {sp.val[0]}..{sp.val[1]} '
             f'| issue hours {sp.test_day[0]}..{sp.test_day[1]} '
             f'| target actuals {sp.test[0]}..{sp.test[1]}')
    log.info(f'Split — train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}')

    m = MODELS[args.model](config)
    issue_times = sp.issue_times
    # Every series shares one hourly grid (t = hours since START, and training
    # windows start at t = 0), so one index per issue hour serves all clients.
    test_start_t = int(test_df.loc[test_df['date'] == sp.test_day[0], 't'].iloc[0])
    tp = trained_phases(m.stride, PERIOD, SEQ_LEN)
    offs = [expected_offset(m.stride, PERIOD, SEQ_LEN, test_start_t + h)
            for h in range(len(issue_times))]
    log.info(f'model={args.model}  stride={m.stride}  future_covariates={m.future_cov_enabled} '
             f'(builder {m.future_cov_builder}, dim {m.future_cov_dim})  epochs={m.epochs}  '
             f'trained phases={tp}  expected offset by issue hour={offs}')

    t0 = time.time()
    m.fit(train_df, val_df=val_df)
    mins = (time.time() - t0) / 60
    log.info(f'Stage-1 training done in {mins:.2f} min')

    wt = art / f'{args.model}_weights.pt'
    _save_weights(m, wt)
    write_manifest(wt, seed=args.seed, config=config, variant=args.model,
                   stage='stage1-weights', origin=sp.origin, dataset='electricity')

    # Every actual up to the last target hour.  predict_at reads only rows
    # strictly before each issue time, so the test-day hours already observed
    # at issue hour h enter its context and nothing later does.
    actuals = pd.concat([train_df, val_df, test_df])[['id', 'date', 'sales']]
    log.info(f'Predicting from {len(issue_times)} issue hours '
             f'{issue_times[0]}..{issue_times[-1]} …')
    t1 = time.time()
    preds = m.predict_at(actuals, issue_times)
    predict_s = time.time() - t1
    _assert_forecasts_usable(preds, args.model)
    fc_path = art / f'{args.model}_forecasts.csv'
    preds.to_csv(fc_path, index=False)
    write_manifest(fc_path, seed=args.seed, config=config, variant=args.model,
                   stage='stage1', origin=sp.origin, dataset='electricity')
    log.info(f'  Forecasts → {fc_path}  ({len(preds):,} rows, '
             f'{preds.issue_time.nunique()} issue hours, inference {predict_s:.2f} s)')

    table, agg = issue_hour_eval(train_df, actuals, preds, m.stride, test_start_t)
    tab_path = art / 'issue_hours.csv'
    table.to_csv(tab_path, index=False)
    log.info('Per issue hour:\n' + table[[
        'issue_hour', 'phase', 'trained', 'expected_offset', 'best_shift',
        'shift_matches_offset', 'mean_rmsse', 'mae_rel_snaive']].to_string(index=False))
    fmt = lambda v: 'n/a' if v is None else f'{v:.4f}'
    log.info(f'mean RMSSE @ {sp.origin} (all issue hours) = {agg["mean_rmsse"]:.5f}  '
             f'MAE/sNaive = {agg["mae_rel_snaive"]:.4f}  '
             f'(sNaive mean RMSSE {agg["snaive_mean_rmsse"]:.5f})')
    log.info(f'trained phases ({agg["n_trained_issue_hours"]}/{agg["n_issue_hours"]} issue '
             f'hours): RMSSE {fmt(agg["mean_rmsse_trained"])} '
             f'MAE/sN {fmt(agg["mae_rel_snaive_trained"])} | untrained: RMSSE '
             f'{fmt(agg["mean_rmsse_untrained"])} MAE/sN {fmt(agg["mae_rel_snaive_untrained"])}'
             f' | best_shift matches offset in {fmt(agg["shift_match_frac"])} of issue hours')

    h0 = table.iloc[0]    # issue hour 0 (midnight): the pre-issue-hour forecast

    # Written LAST: its presence marks the run complete (RESUME in
    # scripts/run_stride_study.sh skips cells that have one).
    summary = {
        'dataset': 'electricity', 'period': PERIOD,
        'model': args.model, 'seed': args.seed, 'stride': m.stride,
        'evaluation': 'issue_hours',
        **{k: _r(v) for k, v in agg.items()},
        'git_sha': git_sha(), 'config': args.config,
        'future_covariates': m.future_cov_enabled,
        'covariate_builder': m.future_cov_builder if m.future_cov_enabled else None,
        'epochs': m.epochs, 'n_series': len(clients), 'client_seed': CLIENT_SEED,
        'origin': sp.origin,
        'test_day': [str(sp.test_day[0]), str(sp.test_day[1])],
        'test_hours': [str(sp.test[0]), str(sp.test[1])],
        'holdout_val': m.holdout_val,
        'max_windows': m.max_windows,
        'n_windows': m.n_windows_,
        'n_windows_before_cap': m.n_windows_total_,
        'early_stopping': m.early_stop_enabled,
        'epochs_run': len(m.val_curve_) or m.epochs,
        'best_epoch': m.best_epoch_,
        'val_curve': [round(v, 6) for v in m.val_curve_],
        'train_minutes': round(mins, 3),
        'predict_seconds': round(predict_s, 3),
        'corr_shift0': round(float(h0['corr_shift0']), 4),
        'best_shift': int(h0['best_shift']),
        'corr_best': round(float(h0['corr_best']), 4),
        'expected_offset': int(h0['expected_offset']),
        'trained_phases': tp,
        'issue_hour_table': [{k: _r(v) for k, v in row.items()}
                             for row in table.to_dict('records')],
        'clients': clients,
    }
    summary_path = art / 'stage1_summary.json'
    json.dump(summary, open(summary_path, 'w'), indent=2)
    log.info(f'Summary → {summary_path}')


if __name__ == '__main__':
    main()
