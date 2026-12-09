"""
Shared Stage-1 runner for the flat (non-hierarchical) stride-study datasets.

scripts/train_electricity.py (hourly, P = 24) and scripts/train_nn5.py (daily,
P = 7) differ only in their data: how to load the panel, where the origins
are, the issue-time spacing (an hour / a day) and a few summary fields.  Both
pass a FlatDataset to run(), which does the rest identically:

  train once (SSMGlobalBase.fit on train, val held out) -> issue a forecast
  from every issue time of the test window (predict_at) -> score each issue
  time and all of them pooled (issue_time_eval) -> write weights, forecasts,
  the per-issue-time table and stage1_summary.json (LAST: its presence marks
  the run complete for RESUME in scripts/run_stride_study.sh).

Names that carry the issue-time unit ('hour' / 'day'):
  table column issue_<unit>, file issue_<unit>s.csv, summary keys
  n_issue_<unit>s, n_trained_issue_<unit>s, issue_<unit>_table and
  evaluation = 'issue_<unit>s'.  For electricity these are exactly the names
  it has always written.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from m5_baselines.data.splits import DEFAULT_ORIGIN, ORIGINS
from m5_baselines.evaluation.flat_metrics import issue_rows, scores_from_rows
from m5_baselines.models.ssm_base import SEQ_LEN, set_seed
from m5_baselines.phase_lock import (expected_offset, phase_fingerprint,
                                     shift_matches_offset, trained_phases)
from m5_baselines.provenance import git_sha, write_manifest
from run_mamba_ablation import _assert_forecasts_usable, _deep_merge, _save_weights
from train_stage1 import MODELS

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FlatDataset:
    """What run() needs to know about one dataset.

    load(n)                    -> long frame id, date, sales, t (grid index from 0)
    split(df, origin, horizon) -> (train, val, test, sp); sp.issue_times are the
                                  forecast issue times, sp.origin the origin name
    summary_fields(sp)         -> dataset-specific summary entries (dates, seeds)
    describe_split(sp)         -> one log line about the split
    """
    name: str
    period: int
    horizon: int
    unit: str
    load: Callable
    split: Callable
    summary_fields: Callable
    describe_split: Callable
    default_n: int
    n_help: str
    config_hint: str
    step: pd.Timedelta = field(default=None)

    def __post_init__(self):
        if self.step is None:
            object.__setattr__(self, 'step', pd.Timedelta(1, unit=self.unit[0]))


def phase_check(test: pd.DataFrame, preds: pd.DataFrame, period: int) -> dict:
    """phase_fingerprint of the all-series total, forecast vs actual."""
    act = test.groupby('date')['sales'].sum().sort_index()
    fc = preds.groupby('date')['point_forecast'].sum().sort_index()
    idx = act.index.intersection(fc.index)
    return phase_fingerprint(act[idx].to_numpy(), fc[idx].to_numpy(), period)


def _r(v, nd=6):
    """Round floats for the JSON summary; numpy scalars become Python ones."""
    if hasattr(v, 'item'):
        v = v.item()
    return round(v, nd) if isinstance(v, float) else v


def issue_time_eval(train_df: pd.DataFrame, actuals: pd.DataFrame, preds: pd.DataFrame,
                    stride: int, test_start_t: int, period: int, step: pd.Timedelta,
                    unit: str):
    """Score predict_at output per issue time and pooled over issue times.

    actuals      : every known row (train + val + test window): id, date, sales.
    test_start_t : grid index t of the first issue time.  Issue time k's
                   context ends (exclusive) at t = test_start_t + k, the index
                   expected_offset and the trained-phase test are taken at.
    step         : grid spacing (an hour, a day); unit names it in the output.
    Returns (table: one row per issue time, aggregates: dict).
    """
    rows = issue_rows(actuals, preds, period)
    issues = [pd.Timestamp(x) for x in sorted(rows['issue_time'].unique())]
    tp = set(trained_phases(stride, period, SEQ_LEN))
    col = f'issue_{unit}'
    table = []
    for tau in issues:
        k = int((tau - issues[0]) / step)
        end = test_start_t + k
        off = expected_offset(stride, period, SEQ_LEN, end)
        r = rows[rows['issue_time'] == tau]
        sc = scores_from_rows(train_df, r)
        tot = r.groupby('date')[['y', 'f']].sum().sort_index()
        ph = phase_fingerprint(tot['y'].to_numpy(), tot['f'].to_numpy(), period)
        table.append({
            col: k, 'issue_time': str(tau), 'issue_end_t': end,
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
        **scores_from_rows(train_df, rows),          # pooled over all issue times
        **part(is_tr, 'trained'), **part(~is_tr, 'untrained'),
        f'n_issue_{unit}s': len(table),
        f'n_trained_issue_{unit}s': int(table['trained'].sum()),
        'shift_match_frac': frac(table['trained'] | ~table['trained']),
        'shift_match_frac_trained': frac(table['trained']),
        'shift_match_frac_untrained': frac(~table['trained']),
    }
    return table, agg


def run(ds: FlatDataset, argv=None):
    """One Stage-1 run of the stride study on `ds` (see the module docstring)."""
    U = ds.unit
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', default='mamba_global', choices=sorted(MODELS))
    ap.add_argument('--base-config', default='configs/default.yaml')
    ap.add_argument('--artifacts-dir', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-series', type=int, default=ds.default_n, help=ds.n_help)
    ap.add_argument('--epochs', type=int, default=0, help='0 = use config value')
    ap.add_argument('--origin', default=DEFAULT_ORIGIN, choices=sorted(ORIGINS),
                    help='rolling-origin test window (O3 = final, sealed)')
    args = ap.parse_args(argv)

    config = yaml.safe_load(open(args.base_config))
    if args.config != args.base_config:
        config = _deep_merge(config, yaml.safe_load(open(args.config)))
    if args.epochs:
        config.setdefault('models', {}).setdefault(args.model, {})['epochs'] = args.epochs
    horizon = int(config['forecast']['horizon'])
    if horizon != ds.horizon:
        raise ValueError(f'{ds.name} runs use forecast.horizon = {ds.horizon}, got {horizon}; '
                         f'pass a {ds.config_hint} config')

    set_seed(args.seed)
    art = Path(args.artifacts_dir); art.mkdir(parents=True, exist_ok=True)

    log.info(f'Loading {ds.name} …')
    f = ds.load(args.n_series)
    series = sorted(f['id'].unique())
    train_df, val_df, test_df, sp = ds.split(f, args.origin, horizon)
    log.info(f'{len(series)} series')
    log.info(ds.describe_split(sp))
    log.info(f'Split — train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}')

    m = MODELS[args.model](config)
    issue_times = sp.issue_times
    # Every series shares one grid (t = steps since the first row, and training
    # windows start at t = 0), so one index per issue time serves all series.
    test_start_t = int(test_df.loc[test_df['date'] == issue_times[0], 't'].iloc[0])
    tp = trained_phases(m.stride, ds.period, SEQ_LEN)
    offs = [expected_offset(m.stride, ds.period, SEQ_LEN, test_start_t + k)
            for k in range(len(issue_times))]
    log.info(f'model={args.model}  stride={m.stride}  sampling={m.sampling}  future_covariates={m.future_cov_enabled} '
             f'(builder {m.future_cov_builder}, dim {m.future_cov_dim})  epochs={m.epochs}  '
             f'device={m.device}  trained phases={tp}  expected offset by issue {U}={offs}')

    t0 = time.time()
    m.fit(train_df, val_df=val_df)
    mins = (time.time() - t0) / 60
    log.info(f'Stage-1 training done in {mins:.2f} min')

    wt = art / f'{args.model}_weights.pt'
    _save_weights(m, wt)
    write_manifest(wt, seed=args.seed, config=config, variant=args.model,
                   stage='stage1-weights', origin=sp.origin, dataset=ds.name)

    # Every actual up to the last target.  predict_at reads only rows strictly
    # before each issue time, so the test-window actuals already observed at
    # an issue time enter its context and nothing later does.
    actuals = pd.concat([train_df, val_df, test_df])[['id', 'date', 'sales']]
    log.info(f'Predicting from {len(issue_times)} issue {U}s '
             f'{issue_times[0]}..{issue_times[-1]} …')
    t1 = time.time()
    preds = m.predict_at(actuals, issue_times)
    predict_s = time.time() - t1
    _assert_forecasts_usable(preds, args.model)
    fc_path = art / f'{args.model}_forecasts.csv'
    preds.to_csv(fc_path, index=False)
    write_manifest(fc_path, seed=args.seed, config=config, variant=args.model,
                   stage='stage1', origin=sp.origin, dataset=ds.name)
    log.info(f'  Forecasts → {fc_path}  ({len(preds):,} rows, '
             f'{preds.issue_time.nunique()} issue {U}s, inference {predict_s:.2f} s)')

    table, agg = issue_time_eval(train_df, actuals, preds, m.stride, test_start_t,
                                 ds.period, ds.step, U)
    tab_path = art / f'issue_{U}s.csv'
    table.to_csv(tab_path, index=False)
    log.info(f'Per issue {U}:\n' + table[[
        f'issue_{U}', 'phase', 'trained', 'expected_offset', 'best_shift',
        'shift_matches_offset', 'mean_rmsse', 'mae_rel_snaive']].to_string(index=False))
    fmt = lambda v: 'n/a' if v is None else f'{v:.4f}'
    log.info(f'mean RMSSE @ {sp.origin} (all issue {U}s) = {agg["mean_rmsse"]:.5f}  '
             f'MAE/sNaive = {agg["mae_rel_snaive"]:.4f}  '
             f'(sNaive mean RMSSE {agg["snaive_mean_rmsse"]:.5f})')
    log.info(f'trained phases ({agg[f"n_trained_issue_{U}s"]}/{agg[f"n_issue_{U}s"]} issue '
             f'{U}s): RMSSE {fmt(agg["mean_rmsse_trained"])} '
             f'MAE/sN {fmt(agg["mae_rel_snaive_trained"])} | untrained: RMSSE '
             f'{fmt(agg["mean_rmsse_untrained"])} MAE/sN {fmt(agg["mae_rel_snaive_untrained"])}'
             f' | best_shift matches offset in {fmt(agg["shift_match_frac"])} of issue {U}s')

    h0 = table.iloc[0]    # the first issue time (electricity: midnight; NN5: Monday)

    # Written LAST: its presence marks the run complete (RESUME in
    # scripts/run_stride_study.sh skips cells that have one).
    summary = {
        'dataset': ds.name, 'period': ds.period,
        'model': args.model, 'seed': args.seed, 'stride': m.stride, 'sampling': m.sampling,
        'evaluation': f'issue_{U}s',
        **{k: _r(v) for k, v in agg.items()},
        'git_sha': git_sha(), 'config': args.config,
        'future_covariates': m.future_cov_enabled,
        'covariate_builder': m.future_cov_builder if m.future_cov_enabled else None,
        'epochs': m.epochs, 'n_series': len(series),
        'origin': sp.origin,
        **ds.summary_fields(sp),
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
        'device': str(m.device),
        'corr_shift0': round(float(h0['corr_shift0']), 4),
        'best_shift': int(h0['best_shift']),
        'corr_best': round(float(h0['corr_best']), 4),
        'expected_offset': int(h0['expected_offset']),
        'trained_phases': tp,
        f'issue_{U}_table': [{k: _r(v) for k, v in row.items()}
                             for row in table.to_dict('records')],
        # Series ids.  The key is 'clients' for every dataset (electricity's
        # name): the aggregator checks forecasts against it.
        'clients': series,
    }
    summary_path = art / 'stage1_summary.json'
    json.dump(summary, open(summary_path, 'w'), indent=2)
    log.info(f'Summary → {summary_path}')
    return summary
