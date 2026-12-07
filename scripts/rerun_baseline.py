"""
Re-run ONE baseline (ets_mint, nbeats, lightgbm or clustered_lstm) on CA_1 or a
department subset and score it with compute_wrmsse, without touching
artifacts/ (default output: artifacts/audit/<model>[_<dept>][_<tag>]/; --out
picks another directory).

Unlike scripts/run_pipeline.py this does not download, rebuild features or run
the other models, and it can restrict the hierarchy to one department (the S
columns of that department plus every S row that still has a child, which for
one department is Total/State/Store/Category/Dept = the department total).

    python scripts/rerun_baseline.py --model ets_mint
    python scripts/rerun_baseline.py --model nbeats --dept FOODS_1 \
        --set models.nbeats.loss=mse models.nbeats.max_steps=500
    python scripts/rerun_baseline.py --model lightgbm --origin O1 --seed 7 \
        --out artifacts/baselines/lightgbm/O1/seed_7

It is also the per-run entry point of batch C (scripts/run_baselines_batch.sh).

Outputs (in the output directory): <model>_forecasts.csv and
<model>_per_series_rmsse.csv (each with a provenance manifest), results.csv,
and summary.json, written LAST (its presence marks the run complete): model,
origin, seed, deterministic, git_sha, wrmsse, mean_rmsse, per_level,
runtime_s, ...  Scoring matches scripts/train_stage1.py: WRMSSE scales and
dollar weights come from the origin's train split (strictly before val), so
the numbers compare directly with the stride-study runs at the same origin.

Torch work is forced onto the CPU (the MPS GPU is reserved for other jobs):
N-BEATS via accelerator=cpu, the clustered LSTM via models.clustered_lstm.device.
The clustered LSTM forecasts from a context that ends the day before the test
window (train + val), like every other model; run_pipeline.py's historical
call ends its context at the end of train.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')
os.environ['CUDA_VISIBLE_DEVICES'] = ''

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import sparse  # noqa: E402

from m5_baselines.data.splits import DEFAULT_ORIGIN, ORIGINS, rolling_origin_split  # noqa: E402
from m5_baselines.evaluation.metrics import compute_wrmsse  # noqa: E402
from m5_baselines.provenance import git_sha, write_manifest  # noqa: E402

MODELS = ('ets_mint', 'nbeats', 'lightgbm', 'clustered_lstm')
# Deterministic given the data (no training randomness): one run per origin
# is enough, and the stride aggregator pairs it with every Mamba seed.
DETERMINISTIC = frozenset({'ets_mint'})
# Columns the univariate / statistical models need; LightGBM reads them all.
SERIES_COLS = ['id', 'dept_id', 'date', 'd_int', 'sales', 'sell_price']


def _parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def _flatten_sets(sets) -> list[str]:
    """--set is append + nargs='*': [[a, b], [c]] -> [a, b, c] (later wins)."""
    out = []
    for group in sets or []:
        out.extend([group] if isinstance(group, str) else group)
    return out


def apply_overrides(config: dict, sets: list[str]) -> dict:
    for s in sets or []:
        key, _, val = s.partition('=')
        node = config
        parts = key.split('.')
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return config


def set_seeds(seed: int, torch_rng: bool = True):
    """Python, numpy and (torch_rng) torch RNGs.

    The LSTM's init and shuffling use torch.  LightGBM / ETS runs skip it so
    torch is never imported before lightgbm (OpenMP double-init on macOS, see
    m5_baselines/models/lightgbm_global.py).
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    if torch_rng:
        import torch
        torch.manual_seed(seed)


def subset_hierarchy(S, order: dict, levels: dict, keep_bottom: list[str]):
    """Restrict (S, order, levels) to the given bottom ids (S column subset)."""
    col = {b: i for i, b in enumerate(order['bottom'])}
    cols = np.array([col[b] for b in keep_bottom])
    S_sub = S.tocsc()[:, cols].tocsr()
    rows = np.flatnonzero(np.asarray(S_sub.sum(axis=1)).ravel() > 0)
    S_sub = S_sub[rows]
    all_sub = [order['all'][r] for r in rows]
    keep = set(all_sub)
    lv_sub = {k: [s for s in v if s in keep] for k, v in levels.items()}
    lv_sub = {k: v for k, v in lv_sub.items() if v}
    return S_sub, {'bottom': list(keep_bottom), 'all': all_sub}, lv_sub


def fit_predict(model_name: str, config: dict, train, val, test, S, order, out: Path):
    """Fit one baseline on (train, val) and forecast the test window.

    Returns (forecast frame [series_id, date, point_forecast, ...], model).
    """
    to_y = lambda d: d[['id', 'date', 'sales']].rename(  # noqa: E731
        columns={'id': 'unique_id', 'date': 'ds', 'sales': 'y'})
    if model_name == 'ets_mint':
        from m5_baselines.models.ets_mint import ETSMinTModel
        S_df = pd.DataFrame(S.toarray(), columns=order['bottom'])
        S_df.insert(0, 'unique_id', order['all'])
        model = ETSMinTModel(config)
        model.fit(pd.concat([to_y(train), to_y(val)]), S_df=S_df)
        return model.predict(), model
    if model_name == 'nbeats':
        from m5_baselines.models.nbeats import NBEATSModel
        nb = config.setdefault('models', {}).setdefault('nbeats', {})
        nb['accelerator'] = 'cpu'
        nb.setdefault('progress_bar', False)
        nb.setdefault('default_root_dir', str(out))
        model = NBEATSModel(config)
        model.fit(to_y(train), val_df=to_y(val))
        return model.predict(), model
    if model_name == 'lightgbm':
        from m5_baselines.models.lightgbm_global import LightGBMGlobalModel
        model = LightGBMGlobalModel(config)
        model.fit(train, val)
        return model.predict(test), model
    if model_name == 'clustered_lstm':
        from m5_baselines.models.clustered_lstm import ClusteredLSTMModel
        config.setdefault('models', {}).setdefault('clustered_lstm', {})['device'] = 'cpu'
        model = ClusteredLSTMModel(config)
        model.fit(train, val)
        return model.predict(test, context_df=pd.concat([train, val])), model
    raise ValueError(f'unknown model {model_name!r}; expected one of {MODELS}')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--dept', default=None, help='restrict to one dept_id, e.g. FOODS_1')
    ap.add_argument('--origin', default=DEFAULT_ORIGIN, choices=sorted(ORIGINS))
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', default=None,
                    help='output directory (default artifacts/audit/<model>[_<dept>][_<tag>])')
    ap.add_argument('--tag', default='', help='suffix for the default output directory')
    ap.add_argument('--set', nargs='*', action='append', default=[],
                    help='config overrides a.b.c=value (repeatable; a later value wins)')
    args = ap.parse_args(argv)
    sets = _flatten_sets(args.set)

    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    for noisy in ('lightning', 'pytorch_lightning', 'lightning.pytorch', 'lightning_fabric'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = apply_overrides(yaml.safe_load(open(args.config)), sets)
    if args.seed is not None:
        config['seed'] = args.seed
    seed = int(config.get('seed', 42))
    horizon = config['forecast']['horizon']
    proc = Path(config['data']['processed_dir'])
    name = args.model + (f'_{args.dept}' if args.dept else '') + (f'_{args.tag}' if args.tag else '')
    out = Path(args.out or f'artifacts/audit/{name}')
    out.mkdir(parents=True, exist_ok=True)
    # LightGBM writes its feature importance into data.artifacts_dir: keep it
    # in this run's directory, never in artifacts/.
    config.setdefault('data', {})['artifacts_dir'] = str(out)
    set_seeds(seed, torch_rng=args.model in ('nbeats', 'clustered_lstm'))

    cols = None if args.model == 'lightgbm' else SERIES_COLS
    feats = pd.read_parquet(proc / 'features.parquet', columns=cols)
    feats['date'] = pd.to_datetime(feats['date'])
    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.loads((proc / 'series_ordering.json').read_text())
    levels = json.loads((proc / 'hierarchy_levels.json').read_text())
    if args.dept:
        keep = [b for b in order['bottom'] if b.startswith(args.dept + '_')]
        S, order, levels = subset_hierarchy(S, order, levels, keep)
        feats = feats[feats['id'].isin(set(keep))]

    train, val, test, days = rolling_origin_split(feats, horizon, args.origin)

    t0 = time.perf_counter()
    preds, model = fit_predict(args.model, config, train, val, test, S, order, out)
    elapsed = time.perf_counter() - t0

    preds['date'] = pd.to_datetime(preds['date'])
    fc_path = out / f'{args.model}_forecasts.csv'
    preds.to_csv(fc_path, index=False)
    res = compute_wrmsse(train[['id', 'date', 'sales', 'sell_price']], test[['id', 'date', 'sales']],
                         preds, S, order, levels)
    row = {'model': name, 'wrmsse': res['wrmsse'], 'mean_rmsse': res['mean_rmsse'],
           **res['per_level'], 'runtime_s': round(elapsed, 1),
           'n_bottom': len(order['bottom']), 'overrides': ' '.join(sets)}
    pd.DataFrame([row]).to_csv(out / 'results.csv', index=False)
    ps_path = out / f'{args.model}_per_series_rmsse.csv'
    res['per_series'].to_csv(ps_path, index=False)
    for artefact in (fc_path, ps_path):
        write_manifest(artefact, seed=seed, config=config, variant=args.model,
                       stage='baseline', origin=days.origin, dept=args.dept)

    # Written LAST: its presence marks the run complete (RESUME in
    # scripts/run_baselines_batch.sh skips runs that have one at the same SHA).
    summary = {
        'model': args.model, 'origin': days.origin, 'seed': seed,
        'deterministic': args.model in DETERMINISTIC,
        'git_sha': git_sha(),
        'wrmsse': round(float(res['wrmsse']), 6),
        'mean_rmsse': round(float(res['mean_rmsse']), 6),
        'per_level': {k: round(float(v), 6) for k, v in res['per_level'].items()},
        'runtime_s': round(elapsed, 1),
        'test_days': [days.test_days[0], days.test_days[-1]],
        'dept': args.dept, 'n_bottom': len(order['bottom']),
        'config': args.config, 'overrides': sets,
    }
    if getattr(model, 'trained_steps', None) is not None:          # N-BEATS
        summary['trained_steps'] = int(model.trained_steps)
    booster = getattr(model, 'model', None)                          # LightGBM
    if args.model == 'lightgbm' and booster is not None:
        summary['best_iteration'] = int(booster.best_iteration)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))


if __name__ == '__main__':
    main()
