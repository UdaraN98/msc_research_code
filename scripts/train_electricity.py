"""
Stride study, second dataset: one Stage-1 run on hourly electricity (P = 24).

The electricity counterpart of scripts/train_stage1.py: same model families,
same SSMGlobalBase training loop, same output files, so
scripts/run_stride_study.sh (DATASET=electricity) drives both.

Data: m5_baselines/data/electricity.py (UCI ElectricityLoadDiagrams20112014,
hourly sums, 2012-2014, N clients drawn with a fixed data seed).  Origins
O1/O2 (dev) and O3 (sealed) are the last three days of 2014, H = 24 h.

Usage
-----
  .venv/bin/python scripts/train_electricity.py --model lstm_global \
      --config configs/elec_stride_s24_cov.yaml --origin O1 --seed 42 \
      --artifacts-dir /tmp/elec_smoke --n-series 5 --epochs 1

Outputs (in --artifacts-dir):
  <model>_weights.pt, <model>_forecasts.csv (+ manifests), and
  stage1_summary.json, written LAST — its presence marks the run complete.

Metrics (m5_baselines/evaluation/flat_metrics.py): mean RMSSE over clients
(scaled by the in-sample one-step naive error on train), pooled MAE relative to
seasonal naive (lag 24), and the phase fingerprint of the all-client total.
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
from m5_baselines.evaluation.flat_metrics import flat_scores
from m5_baselines.models.ssm_base import SEQ_LEN, set_seed
from m5_baselines.phase_lock import expected_offset, phase_fingerprint, trained_phases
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
             f'| test {sp.test[0]}..{sp.test[1]}')
    log.info(f'Split — train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}')

    m = MODELS[args.model](config)
    # Every series shares one hourly grid, so one inference phase serves all.
    inference_end = int(val_df['t'].max()) + 1
    exp_off = expected_offset(m.stride, PERIOD, SEQ_LEN, inference_end)
    log.info(f'model={args.model}  stride={m.stride}  future_covariates={m.future_cov_enabled} '
             f'(builder {m.future_cov_builder}, dim {m.future_cov_dim})  epochs={m.epochs}  '
             f'trained phases={trained_phases(m.stride, PERIOD, SEQ_LEN)}  '
             f'expected offset={exp_off}')

    t0 = time.time()
    m.fit(train_df, val_df=val_df)
    mins = (time.time() - t0) / 60
    log.info(f'Stage-1 training done in {mins:.2f} min')

    wt = art / f'{args.model}_weights.pt'
    _save_weights(m, wt)
    write_manifest(wt, seed=args.seed, config=config, variant=args.model,
                   stage='stage1-weights', origin=sp.origin, dataset='electricity')

    log.info('Predicting …')
    preds = m.predict(test_df)
    _assert_forecasts_usable(preds, args.model)
    fc_path = art / f'{args.model}_forecasts.csv'
    preds.to_csv(fc_path, index=False)
    write_manifest(fc_path, seed=args.seed, config=config, variant=args.model,
                   stage='stage1', origin=sp.origin, dataset='electricity')
    log.info(f'  Forecasts → {fc_path}  ({len(preds):,} rows, {preds.date.nunique()} hours)')

    score = flat_scores(train_df, pd.concat([train_df, val_df]), test_df, preds, PERIOD)
    log.info(f'mean RMSSE @ {sp.origin} = {score["mean_rmsse"]:.5f}  '
             f'MAE/sNaive = {score["mae_rel_snaive"]:.4f}  '
             f'(sNaive mean RMSSE {score["snaive_mean_rmsse"]:.5f})')

    ph = phase_check(test_df, preds)
    log.info(f'PHASE CHECK  corr@0={ph["corr_shift0"]:+.3f}  best={ph["corr_best"]:+.3f} '
             f'at shift {ph["best_shift"]:+d}  (want 0; expected offset {exp_off})')

    # Written LAST: its presence marks the run complete (RESUME in
    # scripts/run_stride_study.sh skips cells that have one).
    summary = {
        'dataset': 'electricity', 'period': PERIOD,
        'model': args.model, 'seed': args.seed, 'stride': m.stride,
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in score.items()},
        'git_sha': git_sha(), 'config': args.config,
        'future_covariates': m.future_cov_enabled,
        'covariate_builder': m.future_cov_builder if m.future_cov_enabled else None,
        'epochs': m.epochs, 'n_series': len(clients), 'client_seed': CLIENT_SEED,
        'origin': sp.origin,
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
        'corr_shift0': round(ph['corr_shift0'], 4), 'best_shift': ph['best_shift'],
        'corr_best': round(ph['corr_best'], 4),
        'expected_offset': exp_off,
        'trained_phases': trained_phases(m.stride, PERIOD, SEQ_LEN),
        'clients': clients,
    }
    summary_path = art / 'stage1_summary.json'
    json.dump(summary, open(summary_path, 'w'), indent=2)
    log.info(f'Summary → {summary_path}')


if __name__ == '__main__':
    main()
