"""
Re-run ONE baseline (ets_mint or nbeats) on CA_1 or a department subset and
score it with compute_wrmsse, without touching artifacts/ (default output:
artifacts/audit/<model>[_<dept>]/).

Unlike scripts/run_pipeline.py this does not download, rebuild features or run
the other models, and it can restrict the hierarchy to one department (the S
columns of that department plus every S row that still has a child, which for
one department is Total/State/Store/Category/Dept = the department total).

    python scripts/rerun_baseline.py --model ets_mint
    python scripts/rerun_baseline.py --model nbeats --dept FOODS_1 \
        --set models.nbeats.loss=mse models.nbeats.max_steps=500

Torch work is forced onto the CPU (the MPS GPU is reserved for other jobs).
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


def _parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def apply_overrides(config: dict, sets: list[str]) -> dict:
    for s in sets or []:
        key, _, val = s.partition('=')
        node = config
        parts = key.split('.')
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return config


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['ets_mint', 'nbeats'])
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--dept', default=None, help='restrict to one dept_id, e.g. FOODS_1')
    ap.add_argument('--origin', default=DEFAULT_ORIGIN, choices=sorted(ORIGINS))
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--tag', default='', help='suffix for the output directory')
    ap.add_argument('--set', nargs='*', default=[], help='config overrides a.b.c=value')
    args = ap.parse_args()

    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    for noisy in ('lightning', 'pytorch_lightning', 'lightning.pytorch', 'lightning_fabric'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    if args.seed is not None:
        config['seed'] = args.seed
    horizon = config['forecast']['horizon']
    proc = Path(config['data']['processed_dir'])
    name = args.model + (f'_{args.dept}' if args.dept else '') + (f'_{args.tag}' if args.tag else '')
    out = Path(args.out or f'artifacts/audit/{name}')
    out.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(proc / 'features.parquet',
                            columns=['id', 'dept_id', 'date', 'd_int', 'sales', 'sell_price'])
    feats['date'] = pd.to_datetime(feats['date'])
    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.loads((proc / 'series_ordering.json').read_text())
    levels = json.loads((proc / 'hierarchy_levels.json').read_text())
    if args.dept:
        keep = [b for b in order['bottom'] if b.startswith(args.dept + '_')]
        S, order, levels = subset_hierarchy(S, order, levels, keep)
        feats = feats[feats['id'].isin(set(keep))]

    train, val, test, days = rolling_origin_split(feats, horizon, args.origin)
    to_y = lambda d: d[['id', 'date', 'sales']].rename(  # noqa: E731
        columns={'id': 'unique_id', 'date': 'ds', 'sales': 'y'})

    t0 = time.perf_counter()
    if args.model == 'ets_mint':
        from m5_baselines.models.ets_mint import ETSMinTModel
        S_df = pd.DataFrame(S.toarray(), columns=order['bottom'])
        S_df.insert(0, 'unique_id', order['all'])
        model = ETSMinTModel(config)
        model.fit(pd.concat([to_y(train), to_y(val)]), S_df=S_df)
        preds = model.predict()
    else:
        import torch
        torch.manual_seed(config.get('seed', 42))
        from m5_baselines.models.nbeats import NBEATSModel
        nb = config.setdefault('models', {}).setdefault('nbeats', {})
        nb['accelerator'] = 'cpu'
        nb.setdefault('progress_bar', False)
        nb.setdefault('default_root_dir', str(out))
        model = NBEATSModel(config)
        model.fit(to_y(train), val_df=to_y(val))
        preds = model.predict()
    elapsed = time.perf_counter() - t0

    preds['date'] = pd.to_datetime(preds['date'])
    preds.to_csv(out / f'{args.model}_forecasts.csv', index=False)
    res = compute_wrmsse(train[['id', 'date', 'sales', 'sell_price']], test[['id', 'date', 'sales']],
                         preds, S, order, levels)
    row = {'model': name, 'wrmsse': res['wrmsse'], 'mean_rmsse': res['mean_rmsse'],
           **res['per_level'], 'runtime_s': round(elapsed, 1),
           'n_bottom': len(order['bottom']), 'overrides': ' '.join(args.set)}
    pd.DataFrame([row]).to_csv(out / 'results.csv', index=False)
    res['per_series'].to_csv(out / f'{args.model}_per_series_rmsse.csv', index=False)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))


if __name__ == '__main__':
    main()
