"""
Mamba Ablation Benchmark
========================
Trains every Mamba variant and produces a comprehensive comparison table.

Variants
--------
Baseline (no reconciliation):
  mamba_global              — raw Mamba, no reconciliation
  mamba_feat                — Mamba + 22 safe features (SSM_SAFE_FEATURE_COLS)

Recon variants (Stage 2 from mamba_global Stage-1 weights):
  mamba_recon_diff_mint_log — log1p-MSE full hierarchy (original method)
  mamba_recon_wrmsse        — differentiable WRMSSE surrogate
  mamba_recon_levelwise     — equal-weight per-level MSE / level variance
  mamba_recon_projection_ols— MinTrace-OLS coherence projection
  mamba_recon_erm           — ERM learned reconciliation matrix G
  mamba_recon_levelwise_wls — WLS weighted by inverse naïve variance
  mamba_recon_sharq_inspired— per-level MAE (robust to outlier events)

Feature + Recon variants (Stage 2 from mamba_feat Stage-1 weights):
  mamba_recon_feat_wrmsse
  mamba_recon_feat_levelwise
  mamba_recon_feat_sharq_inspired

Caching strategy
----------------
  • Base model weights → artifacts/seed_{seed}/mamba_global_weights.pt  (mamba_feat_weights.pt)
  • Forecast caches    → artifacts/seed_{seed}/{variant_name}_forecasts.csv
  If a forecast cache exists the variant is skipped entirely.
  If a weight file exists Stage-1 training is skipped.
  --force ignores all caches and retrains from scratch.

Extra Stage-2 variants
-----------------------
  --config <yaml> deep-merges an experiment config onto configs/default.yaml.
  If that config sets models.mamba_recon.recon_method to a value outside the
  fixed RECON_METHODS sweep (e.g. "learned_mint", "composite_tweedie"), it is
  run as one additional Stage-2 variant alongside the standard 7 — it does
  NOT replace the baseline sweep. Requires mamba_global weights (cached or
  trained fresh in this run) same as any other mamba_recon_* variant.

Seeding
-------
  --seed sets the global RNG seed (default 42) and selects the output
  sub-directory artifacts/seed_{seed}/, so multiple seeds can be run side by
  side without overwriting each other. Aggregate across seeds with
  aggregate_seeds.py.

Usage
-----
  uv run python scripts/run_mamba_ablation.py
  uv run python scripts/run_mamba_ablation.py --seed 1
  uv run python scripts/run_mamba_ablation.py --force

Outputs
-------
  artifacts/seed_{seed}/mamba_ablation_results.csv
  artifacts/seed_{seed}/mamba_ablation_results.md
  artifacts/seed_{seed}/mamba_ablation_dm_tests.csv
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import sparse

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.evaluation.significance import diebold_mariano_test
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mamba_feat import MambaFeatModel
from m5_baselines.models.mamba_recon import MambaDiffReconModel
from m5_baselines.models.mamba_treescan import MambaTreeScanModel
from m5_baselines.models.mamba_recon_feat import MambaReconFeatModel
from m5_baselines.models.ssm_base import set_seed
from m5_baselines.provenance import (write_manifest, check_provenance,
                                     git_sha as _prov_sha, config_hash as _prov_hash)

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)

RECON_METHODS = ['diff_mint_log', 'wrmsse', 'levelwise', 'projection_ols', 'erm', 'levelwise_wls', 'sharq_inspired']
FEAT_RECON_METHODS = ['wrmsse', 'levelwise', 'sharq_inspired']

METHOD_DESC = {
    'mamba_global': 'Raw Mamba — no reconciliation',
    'mamba_feat': 'Mamba + 22 safe features — no reconciliation',
    'mamba_recon_diff_mint_log': 'Stage 2 log1p-MSE (original method)',
    'mamba_recon_wrmsse': 'Stage 2 WRMSSE surrogate',
    'mamba_recon_levelwise': 'Stage 2 equal-weight per-level MSE',
    'mamba_recon_projection_ols': 'Stage 2 MinTrace-OLS projection',
    'mamba_recon_erm': 'Stage 2 ERM learned matrix G',
    'mamba_recon_levelwise_wls': 'Stage 2 WLS by inverse naïve variance',
    'mamba_recon_sharq_inspired': 'Stage 2 per-level MAE (outlier-robust)',
    'mamba_recon_learned_mint': 'Stage 2 learned-weight MinTrace projection (Exp F1, level-tied W)',
    'mamba_recon_learned_mint_node': 'Stage 2 learned-weight MinTrace projection (Exp F1b, per-node W)',
    'mamba_recon_composite_tweedie': 'Stage 2 Tweedie NLL + level-MSE composite (Exp B)',
    'mamba_recon_feat_wrmsse': 'Features + Stage 2 WRMSSE surrogate',
    'mamba_recon_feat_levelwise': 'Features + Stage 2 per-level MSE',
    'mamba_recon_feat_sharq_inspired': 'Features + Stage 2 per-level MAE',
}


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _copy_model_state(src, dst):
    """Deep-copy trained state from src to dst."""
    dst.net = copy.deepcopy(src.net).to(dst.device)
    dst.scales_ = dict(src.scales_)
    dst.history_ = src.history_.copy() if src.history_ is not None else None

    # The covariate table is built in fit() and is not part of net/scales, so
    # without this a Stage-2 model silently runs with future_cov_=None while
    # its weights were trained expecting covariates.
    if getattr(src, 'future_cov_enabled', False):
        dst.future_cov_enabled = True
        dst.future_cov_ = src.future_cov_

    if src.input_mode == 'features':
        dst.input_mode = src.input_mode
        dst.feature_cols = list(src.feature_cols)
        dst.feat_mean_ = dict(src.feat_mean_)
        dst.feat_std_ = dict(src.feat_std_)
        dst.feat_history_ = src.feat_history_.copy() if src.feat_history_ is not None else None


def _assert_forecasts_usable(preds: pd.DataFrame, variant: str) -> None:
    """Refuse to cache a forecast frame that is wholly or mostly NaN.

    An all-NaN CSV is indistinguishable from missing data downstream: the
    accumulation step globs it back in, WRMSSE reports a blank, and the row
    still appears in the results table. Four of ten variants entered the table
    that way in the first regeneration attempt.
    """
    col = 'point_forecast'
    if col not in preds.columns:
        raise RuntimeError(f'{variant}: forecast frame has no {col} column')
    nan_frac = float(preds[col].isna().mean())
    if nan_frac > 0:
        raise RuntimeError(
            f'{variant}: {nan_frac:.1%} of {col} values are NaN '
            f'({preds[col].isna().sum():,}/{len(preds):,} rows). Refusing to write '
            'the cache -- a NaN forecast scores as missing data, not as a failure.'
        )


def _save_weights(model, path: Path):
    torch.save({
        'state_dict': model.net.state_dict(),
        'scales_': model.scales_,
        'input_mode': model.input_mode,
        'feature_cols': model.feature_cols,
        'feat_mean_': model.feat_mean_,
        'feat_std_': model.feat_std_,
        'loss_type': getattr(model, 'loss_type', 'mse'),
        'tweedie_p': getattr(model, 'tweedie_p', 1.3),
    }, path)
    log.info(f'  Weights → {path}')


def _load_weights(model, path: Path, train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Load cached weights; set feature attrs before building network."""
    state = torch.load(path, map_location=model.device, weights_only=False)

    model.input_mode = state['input_mode']
    model.feature_cols = state['feature_cols']
    model.feat_mean_ = state['feat_mean_']
    model.feat_std_ = state['feat_std_']
    if 'loss_type' in state:
        model.loss_type = state['loss_type']
    if 'tweedie_p' in state:
        model.tweedie_p = state['tweedie_p']

    if model.net is None:
        model.net = model._build_network().to(model.device)
    model.net.load_state_dict(state['state_dict'])
    model.scales_ = state['scales_']

    needed = ['id', 'date', 'sales']
    combined = pd.concat([train_df[needed], val_df[needed]]).sort_values(['id', 'date'])
    combined['date'] = pd.to_datetime(combined['date'])
    model.history_ = combined

    if model.input_mode == 'features' and model.feature_cols:
        fcols = ['id', 'date', 'sales'] + model.feature_cols
        present = [c for c in fcols if c in train_df.columns]
        fh = pd.concat([train_df[present], val_df[present]]).sort_values(['id', 'date'])
        fh['date'] = pd.to_datetime(fh['date'])
        model.feat_history_ = fh

    log.info(f'  Weights loaded ← {path}')


def _to_series_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[['id', 'date', 'sales']].copy()
    out['date'] = pd.to_datetime(out['date'])
    return out


def _run_dm_tests(model_preds: dict, test_bottom: pd.DataFrame) -> list:
    names = list(model_preds.keys())
    rows = []

    tb = test_bottom.copy()
    tb['date'] = pd.to_datetime(tb['date'])

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, m2 = names[i], names[j]

            p1 = model_preds[m1].rename(columns={'point_forecast': 'pf1'})
            p2 = model_preds[m2].rename(columns={'point_forecast': 'pf2'})

            merged = (
                tb[['id', 'date', 'sales']]
                .rename(columns={'id': 'series_id'})
                .merge(p1[['series_id', 'date', 'pf1']], on=['series_id', 'date'])
                .merge(p2[['series_id', 'date', 'pf2']], on=['series_id', 'date'])
                .sort_values(['series_id', 'date'])
            )
            if merged.empty:
                continue

            y, f1, f2 = (merged[c].values.astype(float) for c in ('sales', 'pf1', 'pf2'))
            dm_stat, p_val = diebold_mariano_test(y, f1, f2, h=28, loss='mse')

            if p_val >= 0.05:
                better = 'neither (p≥0.05)'
            elif dm_stat > 0:
                better = m2
            else:
                better = m1

            rows.append({
                'model_1': m1, 'model_2': m2,
                'DM_stat': round(dm_stat, 4), 'p_value': round(p_val, 4),
                'better': better,
            })

    return rows


def _ensure_base_weights(model, wt_path: Path, fc_path: Path, train_fn, force: bool) -> bool:
    """
    Is this base model safe for dependent variants to build on?

    Readiness requires BOTH a net in memory AND weights persisted to disk.
    Checking `model.net is not None` alone is not enough: fit() builds the net
    before training, so a run that crashes mid-training leaves a populated
    `net` holding partially-trained weights that were never saved. Dependent
    variants then proceed on it and produce plausible-looking numbers with
    nothing in the results table indicating the base model failed.

    Observed for real: mamba_feat crashed in its validation pass after one
    epoch, wrote no weights, and all three mamba_recon_feat_* variants ran on
    the half-trained net regardless.
    """
    if model.net is None:
        return False
    if not wt_path.exists():
        log.error(
            f'  {wt_path.name} missing though a net is in memory — base model '
            'training did not complete. Refusing to run dependent variants on '
            'partially-trained weights.'
        )
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins on conflicts)."""
    result = dict(base)
    for k, v in override.items():
        if k == '_base':
            continue  # meta-key, not a real config value
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--force', action='store_true', help='Clear all caches and retrain from scratch')
    parser.add_argument('--allow-mixed-provenance', action='store_true',
                        help='Merge cached results produced by a different code state. '
                             'The resulting table will not be reproducible from any '
                             'single commit; a loud warning is printed.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (selects artifacts/seed_{seed}/)')
    parser.add_argument('--artifacts-dir', default='artifacts', help='Base artifacts directory (default: artifacts)')
    parser.add_argument(
        '--calibrate-lambda', action='store_true',
        help='Enable lambda calibration pass before composite_tweedie Stage-2 fine-tuning '
             '(logs ‖∇tweedie‖ / ‖∇recon‖ ratio and suggested λ).',
    )
    parser.add_argument(
        '--config', default=None, metavar='YAML',
        help='Optional experiment config to deep-merge on top of configs/default.yaml. '
             'Only keys present in the experiment file are overridden; everything else '
             'inherits the default. Example: configs/exp_A_p1.3.yaml',
    )
    parser.add_argument(
        '--only', default=None, metavar='VARIANT',
        help='Run exactly one Stage-2 variant, then exit before accumulation and '
             'scoring. Raw-arm method name (e.g. levelwise_wls) or feat:METHOD for '
             'the feature arm (e.g. feat:wrmsse). Intended for per-variant process '
             'isolation: re-seeding cannot reset allocator or library state, so a '
             'variant run after nine others is not running under the same conditions '
             'as the first. One interpreter per variant makes each row independent of '
             'the order it was produced in.',
    )
    parser.add_argument(
        '--stage1-only', action='store_true',
        help='Train/predict the Stage-1 base models (mamba_global, mamba_feat), then '
             'exit before Stage 2. Pairs with --only for the isolated flow.',
    )
    args = parser.parse_args()

    set_seed(args.seed)

    log.info('======================================================================')
    log.info('Mamba Ablation Benchmark')
    log.info('======================================================================')

    with open('configs/default.yaml') as f:
        config = yaml.safe_load(f)

    extra_recon_methods = []
    extra_variant_names = {}   # {method: variant_name} — lets two configs share a
                                # recon_method but stay distinct cache entries (e.g.
                                # F1 vs F1b both use "learned_mint" with different
                                # mint_w_tying; variant_suffix disambiguates them).
    if args.config:
        with open(args.config) as f:
            exp_cfg = yaml.safe_load(f)
        config = _deep_merge(config, exp_cfg)
        log.info(f'Experiment config applied: {args.config}')

        # The Stage-2 loop below always iterates the fixed RECON_METHODS list
        # and overwrites recon_method per iteration — a config-requested
        # method outside that list (e.g. learned_mint, composite_tweedie)
        # would otherwise never actually run despite being "applied" above.
        # Add it as one extra sweep entry instead of replacing the baseline sweep.
        mr_cfg = config.get('models', {}).get('mamba_recon', {})
        requested = mr_cfg.get('recon_method')
        if requested and requested not in RECON_METHODS:
            extra_recon_methods = [requested]
            suffix = mr_cfg.get('variant_suffix', '')
            variant_name = f'mamba_recon_{requested}' + (f'_{suffix}' if suffix else '')
            extra_variant_names[requested] = variant_name
            log.info(f'  Extra Stage-2 variant requested via --config: {requested} -> {variant_name}')

    # Resolved before the Stage-1 phases so they can tell which base model this
    # invocation actually needs: a feature-arm variant must never trigger a
    # mamba_global retrain (1.5 h) it has no use for, and vice versa.
    only_raw, only_feat = None, None
    if args.only:
        if args.only.startswith('feat:'):
            only_feat = args.only.split(':', 1)[1]
            if only_feat not in FEAT_RECON_METHODS:
                raise SystemExit(f'--only feat:{only_feat!r} unknown; '
                                 f'feature arm supports {FEAT_RECON_METHODS}')
        else:
            only_raw = args.only
            allowed = RECON_METHODS + extra_recon_methods
            if only_raw not in allowed:
                raise SystemExit(f'--only {only_raw!r} unknown; raw arm supports {allowed}')
        log.info(f'--only: restricted to {args.only}')

    # ── Resolved-config banner ───────────────────────────────────────────────
    # Print what is ACTUALLY active before a multi-hour run. Two flags in this
    # project have silently failed to reach the model (a dead scan_mode key,
    # and an allow-list config forwarder that dropped whole sections), each
    # costing a full run.
    _mg = config.get('models', {}).get('mamba_global', {})
    log.info('══ Resolved run configuration ' + '═' * 48)
    log.info(f'  git SHA           : {_prov_sha()}')
    log.info(f'  seed              : {args.seed}   force={args.force}   '
             f'allow_mixed_provenance={args.allow_mixed_provenance}')
    log.info(f'  config hash       : {_prov_hash(config)}')
    log.info(f'  stride            : {config.get("train", {}).get("stride", 7)}')
    log.info(f'  future_covariates : {config.get("future_covariates", {}).get("enabled", False)}')
    log.info(f'  phase_aligned     : {config.get("inference", {}).get("phase_aligned", False)}')
    log.info(f'  loss              : {config.get("loss", {}).get("type", "mse")}')
    log.info(f'  scan_mode         : {_mg.get("scan_mode")}   epochs={_mg.get("epochs")}')
    log.info('═' * 78)

    proc = Path(config['data']['processed_dir'])
    horizon = int(config['forecast']['horizon'])
    art = Path(args.artifacts_dir) / f'seed_{args.seed}'
    art.mkdir(parents=True, exist_ok=True)

    # --force: physically clear the reconciliation caches rather than merely
    # ignoring them.  Ignoring is not enough — the Phase-3b accumulation step
    # globs cached forecasts back in, so stale rows from an earlier code state
    # survive a "forced" run and end up merged into the results table. That is
    # exactly how the published ablation came to mix outputs written 10 June
    # with code first committed 14 June.
    if args.force:
        stale = sorted(art.glob('mamba_recon_*_forecast*')) + \
                sorted(art.glob('mamba_recon_*_per_series_rmsse.csv'))
        for f in stale:
            f.unlink()
        log.info(f'--force: cleared {len(stale)} cached reconciliation artefact(s) from {art}')
        if stale:
            log.info(f'         e.g. {stale[0].name}')

    S_matrix = sparse.load_npz(proc / 'S_matrix.npz')
    with open(proc / 'series_ordering.json') as f:
        order = json.load(f)
    with open(proc / 'hierarchy_levels.json') as f:
        hierarchy_levels = json.load(f)

    log.info('Loading features …')
    features_df = pd.read_parquet(proc / 'features.parquet')
    features_df['date'] = pd.to_datetime(features_df['date'])

    max_day = int(features_df['d_int'].max())
    test_days = list(range(max_day - horizon + 1, max_day + 1))
    val_days = list(range(max_day - 2 * horizon + 1, max_day - horizon + 1))

    test_df = features_df[features_df['d_int'].isin(test_days)].copy()
    val_df = features_df[features_df['d_int'].isin(val_days)].copy()
    train_df = features_df[~features_df['d_int'].isin(test_days + val_days)].copy()

    log.info(f'Split — train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}')
    log.info(f'Test: {test_df["date"].min().date()} → {test_df["date"].max().date()}')

    train_bottom = train_df[['id', 'date', 'sales', 'sell_price']].copy()
    test_bottom = test_df[['id', 'date', 'sales']].copy()

    train_s = _to_series_df(train_df)
    val_s = _to_series_df(val_df)

    model_preds = {}
    runtimes = {}

    # ── Phase 1a: mamba_global (Stage 1) ────────────────────────────────────
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 1a: mamba_global (Stage 1)')
    log.info('──────────────────────────────────────────────────────────────────────')

    global_fc_path = art / 'mamba_global_forecasts.csv'
    global_wt_path = art / 'mamba_global_weights.pt'
    mamba_global = MambaGlobalModel(config)

    if not args.force and global_fc_path.exists():
        log.info(f'  Forecast cache hit → {global_fc_path}')
        model_preds['mamba_global'] = pd.read_csv(global_fc_path, parse_dates=['date'])
        runtimes['mamba_global'] = None
    else:
        t0 = time.perf_counter()
        try:
            if not args.force and global_wt_path.exists():
                _load_weights(mamba_global, global_wt_path, train_s, val_s)
            else:
                log.info('  Training mamba_global …')
                mamba_global.fit(train_s, val_df=val_s)
                _save_weights(mamba_global, global_wt_path)

            preds = mamba_global.predict(test_df)
            preds['date'] = pd.to_datetime(preds['date'])
            _assert_forecasts_usable(preds, 'mamba_global')
            preds.to_csv(global_fc_path, index=False)
            write_manifest(global_fc_path, seed=args.seed, config=config,
                           variant='mamba_global', stage='stage1')
            if global_wt_path.exists():
                write_manifest(global_wt_path, seed=args.seed, config=config,
                               variant='mamba_global', stage='stage1-weights')

            elapsed = time.perf_counter() - t0
            runtimes['mamba_global'] = round(elapsed, 1)
            model_preds['mamba_global'] = preds
            log.info(f'  Done ({elapsed:.0f}s) → {global_fc_path}')
        except Exception:
            log.error('  mamba_global FAILED')
            traceback.print_exc()

    def _variant_name(method: str) -> str:
        return extra_variant_names.get(method, f'mamba_recon_{method}')

    recon_variants_missing = [
        m for m in RECON_METHODS + extra_recon_methods
        if (only_feat is None and (only_raw is None or m == only_raw))
        and (args.force or not (art / f'{_variant_name(m)}_forecasts.csv').exists())
    ]

    if mamba_global.net is None and recon_variants_missing:
        if global_wt_path.exists():
            try:
                _load_weights(mamba_global, global_wt_path, train_s, val_s)
            except Exception:
                log.error('  Could not load mamba_global weights for Stage 2')
        else:
            try:
                log.info('  Retraining mamba_global (weights missing, needed for Stage 2) …')
                mamba_global.fit(train_s, val_df=val_s)
                _save_weights(mamba_global, global_wt_path)
            except Exception:
                log.error('  mamba_global retrain FAILED')
                traceback.print_exc()

    global_ready = mamba_global.net is not None

    # ── Phase 1b: mamba_feat (Stage 1, feature mode) ────────────────────────
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 1b: mamba_feat (Stage 1, feature mode)')
    log.info('──────────────────────────────────────────────────────────────────────')

    feat_fc_path = art / 'mamba_feat_forecasts.csv'
    feat_wt_path = art / 'mamba_feat_weights.pt'
    mamba_feat = MambaFeatModel(config)

    if not args.force and feat_fc_path.exists():
        log.info(f'  Forecast cache hit → {feat_fc_path}')
        model_preds['mamba_feat'] = pd.read_csv(feat_fc_path, parse_dates=['date'])
        runtimes['mamba_feat'] = None
    else:
        t0 = time.perf_counter()
        try:
            if not args.force and feat_wt_path.exists():
                _load_weights(mamba_feat, feat_wt_path, train_df, val_df)
            else:
                log.info('  Training mamba_feat (22 safe features) …')
                mamba_feat.fit(train_df, val_df=val_df)
                _save_weights(mamba_feat, feat_wt_path)

            preds = mamba_feat.predict(test_df)
            preds['date'] = pd.to_datetime(preds['date'])
            _assert_forecasts_usable(preds, 'mamba_feat')
            preds.to_csv(feat_fc_path, index=False)
            write_manifest(feat_fc_path, seed=args.seed, config=config,
                           variant='mamba_feat', stage='stage1')
            if feat_wt_path.exists():
                write_manifest(feat_wt_path, seed=args.seed, config=config,
                               variant='mamba_feat', stage='stage1-weights')

            elapsed = time.perf_counter() - t0
            runtimes['mamba_feat'] = round(elapsed, 1)
            model_preds['mamba_feat'] = preds
            log.info(f'  Done ({elapsed:.0f}s) → {feat_fc_path}')
        except Exception:
            log.error('  mamba_feat FAILED')
            traceback.print_exc()

    feat_recon_missing = [
        m for m in FEAT_RECON_METHODS
        if (only_raw is None and (only_feat is None or m == only_feat))
        and (args.force or not (art / f'mamba_recon_feat_{m}_forecasts.csv').exists())
    ]

    if mamba_feat.net is None and feat_recon_missing:
        if feat_wt_path.exists():
            try:
                _load_weights(mamba_feat, feat_wt_path, train_df, val_df)
            except Exception:
                log.error('  Could not load mamba_feat weights')
        else:
            try:
                log.info('  Retraining mamba_feat (needed for Phase 3) …')
                mamba_feat.fit(train_df, val_df=val_df)
                _save_weights(mamba_feat, feat_wt_path)
            except Exception:
                log.error('  mamba_feat retrain FAILED')
                traceback.print_exc()

    feat_ready = mamba_feat.net is not None

    if args.stage1_only:
        log.info('\n--stage1-only: Stage-1 base models complete; exiting before Stage 2.')
        return

    # ── Phase 2: mamba_recon — 7 reconciliation methods ─────────────────────
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 2: mamba_recon — 7 reconciliation methods')
    log.info('──────────────────────────────────────────────────────────────────────')

    for method in RECON_METHODS + extra_recon_methods:
        if only_feat is not None or (only_raw is not None and method != only_raw):
            continue
        # Re-seed per variant. Without this the script seeds once and runs
        # variants in sequence, so each starts from whatever RNG state its
        # predecessors left — variant ORDER silently affects results, and a
        # variant's number depends on which variants ran before it.
        set_seed(args.seed)
        variant_name = _variant_name(method)
        fc_path = art / f'{variant_name}_forecasts.csv'

        if method == 'diff_mint_log':
            legacy_path = art / 'mamba_recon_forecasts.csv'
            if not args.force and legacy_path.exists() and not fc_path.exists():
                import shutil
                shutil.copy2(legacy_path, fc_path)
                log.info(f'  {variant_name}: copied from legacy → {fc_path}')

        if not args.force and fc_path.exists():
            log.info(f'  {variant_name}: forecast cache hit')
            model_preds[variant_name] = pd.read_csv(fc_path, parse_dates=['date'])
            runtimes[variant_name] = None
            continue

        if not global_ready:
            log.warning(f'  {variant_name}: skipping — mamba_global weights unavailable')
            continue

        log.info(f'  {variant_name}: Stage 2 fine-tuning …')
        t0 = time.perf_counter()
        try:
            cfg_v = copy.deepcopy(config)
            mr = dict(cfg_v.get('models', {}).get('mamba_recon', {}))
            mr['recon_method'] = method
            mr['pre_epochs'] = 0
            if args.calibrate_lambda:
                mr['calibrate_lambda'] = True
            cfg_v['models']['mamba_recon'] = mr

            # Exp F2: models.mamba_recon.treescan.enabled=true runs the extra
            # Stage-T cross-level fine-tune (see mamba_treescan.py) between
            # Stage 1 and Stage 2, using the same recon_method for Stage 2.
            use_treescan = bool(mr.get('treescan', {}).get('enabled', False))
            model_cls = MambaTreeScanModel if use_treescan else MambaDiffReconModel
            model_v = model_cls(cfg_v)
            _copy_model_state(mamba_global, model_v)
            model_v.fit(train_s, val_df=val_s, S_matrix=S_matrix, series_order=order, hierarchy_levels=hierarchy_levels)

            preds = model_v.predict(test_df)
            preds['date'] = pd.to_datetime(preds['date'])
            _assert_forecasts_usable(preds, variant_name)
            preds.to_csv(fc_path, index=False)
            write_manifest(fc_path, seed=args.seed, config=cfg_v,
                           variant=variant_name, method=method)

            elapsed = time.perf_counter() - t0
            runtimes[variant_name] = round(elapsed, 1)
            model_preds[variant_name] = preds
            log.info(f'    Done ({elapsed:.0f}s) → {fc_path}')
        except Exception:
            log.error(f'  {variant_name} FAILED')
            traceback.print_exc()

    # ── Phase 3: mamba_recon_feat — 3 reconciliation methods ────────────────
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 3: mamba_recon_feat — 3 reconciliation methods')
    log.info('──────────────────────────────────────────────────────────────────────')

    for method in FEAT_RECON_METHODS:
        if only_raw is not None or (only_feat is not None and method != only_feat):
            continue
        set_seed(args.seed)          # see note in the Stage-2 loop above
        variant_name = f'mamba_recon_feat_{method}'
        fc_path = art / f'{variant_name}_forecasts.csv'

        if not args.force and fc_path.exists():
            log.info(f'  {variant_name}: forecast cache hit')
            model_preds[variant_name] = pd.read_csv(fc_path, parse_dates=['date'])
            runtimes[variant_name] = None
            continue

        if not feat_ready:
            log.warning(f'  {variant_name}: skipping — mamba_feat weights unavailable')
            continue

        log.info(f'  {variant_name}: Stage 2 fine-tuning …')
        t0 = time.perf_counter()
        try:
            cfg_v = copy.deepcopy(config)
            for sect in ('mamba_recon', 'mamba_recon_feat'):
                s = dict(cfg_v.get('models', {}).get(sect, {}))
                s['recon_method'] = method
                s['pre_epochs'] = 0
                s['input_mode'] = 'features'
                cfg_v['models'][sect] = s

            model_v = MambaReconFeatModel(cfg_v)
            _copy_model_state(mamba_feat, model_v)
            model_v.fit(train_df, val_df=val_df, S_matrix=S_matrix, series_order=order, hierarchy_levels=hierarchy_levels)

            preds = model_v.predict(test_df)
            preds['date'] = pd.to_datetime(preds['date'])
            _assert_forecasts_usable(preds, variant_name)
            preds.to_csv(fc_path, index=False)
            write_manifest(fc_path, seed=args.seed, config=cfg_v,
                           variant=variant_name, method=method)

            elapsed = time.perf_counter() - t0
            runtimes[variant_name] = round(elapsed, 1)
            model_preds[variant_name] = preds
            log.info(f'    Done ({elapsed:.0f}s) → {fc_path}')
        except Exception:
            log.error(f'  {variant_name} FAILED')
            traceback.print_exc()

    if args.only:
        log.info(f'\n--only {args.only}: variant written. Skipping accumulation, WRMSSE '
                 'and DM phases — run once without --only to score the full table.')
        return

    # ── Phase 3b: pick up any other cached variants from prior --config runs ─
    # (e.g. F1/F1b/F2/F3 each request only their own extra_recon_methods
    # entry — without this, each run's results table/DM tests would show
    # only the fixed 7 + its own variant, silently dropping every OTHER
    # experiment's row instead of accumulating them.)
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 3b: other cached variants (from prior experiment runs)')
    log.info('──────────────────────────────────────────────────────────────────────')
    accumulated = [fc for fc in sorted(art.glob('mamba_recon_*_forecasts.csv'))
                   if fc.stem.removesuffix('_forecasts') not in model_preds]
    # This glob is what carried 10-June forecasts into every later table. Check
    # provenance BEFORE merging: refuse mixed code states unless asked.
    if accumulated:
        check_provenance(accumulated, allow_mixed=args.allow_mixed_provenance)
    for fc_path in accumulated:
        variant_name = fc_path.stem.removesuffix('_forecasts')
        log.info(f'  {variant_name}: forecast cache hit (other experiment run)')
        model_preds[variant_name] = pd.read_csv(fc_path, parse_dates=['date'])
        runtimes[variant_name] = None

    # ── Phase 4: WRMSSE evaluation ──────────────────────────────────────────
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 4: WRMSSE evaluation')
    log.info('──────────────────────────────────────────────────────────────────────')

    results = []
    for name, preds in model_preds.items():
        preds['date'] = pd.to_datetime(preds['date'])
        try:
            wres = compute_wrmsse(
                train_bottom=train_bottom, test_bottom=test_bottom, pred_bottom=preds,
                S=S_matrix, series_order=order, hierarchy_levels=hierarchy_levels,
            )
            row = {
                'model': name,
                'wrmsse': round(wres['wrmsse'], 5),
                'mean_rmsse': round(wres['mean_rmsse'], 5),
                'runtime_s': runtimes.get(name),
            }
            for lvl, val in sorted(wres['per_level'].items()):
                row[lvl] = round(val, 5)
            results.append(row)

            wres['per_series']['model'] = name
            wres['per_series'].to_csv(art / f'{name}_per_series_rmsse.csv', index=False)
            log.info(f'  {name:44s} WRMSSE={row["wrmsse"]:.5f}')
        except Exception:
            log.error(f'  WRMSSE failed for {name}')
            traceback.print_exc()

    # ── Phase 5: Diebold-Mariano tests ──────────────────────────────────────
    log.info('\n──────────────────────────────────────────────────────────────────────')
    log.info('Phase 5: Diebold-Mariano tests')
    log.info('──────────────────────────────────────────────────────────────────────')

    dm_rows = _run_dm_tests(model_preds, test_bottom)
    if dm_rows:
        pd.DataFrame(dm_rows).to_csv(art / 'mamba_ablation_dm_tests.csv', index=False)
        log.info(f'  {len(dm_rows)} DM tests → {art}/mamba_ablation_dm_tests.csv')

    if not results:
        log.warning('No results to write.')
        return

    results_df = pd.DataFrame(results)
    level_cols = sorted(
        (c for c in results_df.columns if c.startswith('Level_')),
        key=lambda s: int(s.split('_')[1]),
    )
    ordered = ['model', 'wrmsse', 'mean_rmsse'] + level_cols + ['runtime_s']
    ordered = [c for c in ordered if c in results_df.columns]
    results_df = results_df.reindex(columns=ordered)

    results_df.to_csv(art / 'mamba_ablation_results.csv', index=False)
    md_table = results_df.to_markdown(index=False)

    stores = config['data']['stores']
    n_bottom = len(order['bottom'])

    with open(art / 'mamba_ablation_results.md', 'w') as f:
        f.write('# Mamba Ablation Benchmark\n\n')
        f.write(f'Stores: `{stores}`  |  Horizon: {horizon}d  |  {n_bottom:,} bottom-level series\n\n')
        f.write('## Models\n\n')
        f.write('| Variant | Description |\n|---|---|\n')
        for n in results_df['model']:
            f.write(f'| {n} | {METHOD_DESC.get(n, n)} |\n')
        f.write('\n')
        f.write(
            '**Stage-1 base** for `mamba_recon_*` = `mamba_global` pretrained weights.  \n'
            '**Stage-1 base** for `mamba_recon_feat_*` = `mamba_feat` pretrained weights.  \n'
            '**Safe features** = SSM_SAFE_FEATURE_COLS (22: lags, rolling, price, release).  \n'
            'No post-hoc reconciliation applied at inference for any variant.\n\n'
        )
        f.write('## Per-Level WRMSSE (official M5 formula)\n\n')
        f.write(md_table + '\n\n')
        if dm_rows:
            f.write('## Diebold-Mariano Pairwise Tests\n\n')
            f.write(pd.DataFrame(dm_rows).to_markdown(index=False) + '\n\n')
        f.write('## Notes\n\n')
        f.write('- WRMSSE = (1/12) Σ_l level-WRMSSE (official M5 formula).\n')
        f.write('- Stage-2 fine-tuning: 10 epochs, lr×0.1, AdamW.\n')
        f.write('- ERM: reconciliation matrix G (n_bottom×n_all) trained jointly; OLS-initialised.\n')
        f.write('- DM test: d = e₁²−e₂²; positive stat → model_1 higher loss → model_2 better.\n')

    log.info('\n======================================================================')
    log.info('Ablation results:\n' + md_table)
    log.info('======================================================================')
    log.info(f'Saved → {art}/mamba_ablation_results.{{csv,md}}')
    log.info('Done.')


if __name__ == '__main__':
    main()
