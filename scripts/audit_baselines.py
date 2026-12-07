"""
Diagnostics for the ETS+MinT and N-BEATS baselines (artifacts/audit/BASELINE_AUDIT.md).

Reads a saved bottom-level forecast CSV (series_id, date, point_forecast),
re-scores it with compute_wrmsse and prints, per hierarchy level:

  * weighted RMSSE,
  * forecast / actual volume ratio over the test window (bias / scale),
  * the store-total phase fingerprint (best circular shift vs actuals),
  * date alignment (forecast dates vs test dates) and missing ids.

Optional --relabel-ets undoes the ETS+MinT id permutation of the June run
(row i of the reconciled matrix's bottom block is item order['all'][-n+i],
but was written under order['bottom'][i]) so the June forecasts can be
re-scored without refitting.

    python scripts/audit_baselines.py --forecasts <csv> [--relabel-ets]
           [--shift-days K] [--out artifacts/audit/<name>_levels.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.append(str(Path(__file__).resolve().parent.parent))

from m5_baselines.data.splits import DEFAULT_ORIGIN, rolling_origin_split  # noqa: E402
from m5_baselines.evaluation.metrics import _build_matrix, compute_wrmsse  # noqa: E402
from m5_baselines.phase_lock import phase_fingerprint  # noqa: E402


def load_context(processed_dir: str = 'data/processed', origin: str = DEFAULT_ORIGIN,
                 horizon: int = 28) -> dict:
    p = Path(processed_dir)
    feats = pd.read_parquet(p / 'features.parquet',
                            columns=['id', 'date', 'd_int', 'sales', 'sell_price'])
    feats['date'] = pd.to_datetime(feats['date'])
    train, val, test, days = rolling_origin_split(feats, horizon, origin)
    order = json.loads((p / 'series_ordering.json').read_text())
    levels = json.loads((p / 'hierarchy_levels.json').read_text())
    S = sparse.load_npz(p / 'S_matrix.npz')
    return dict(train=train[['id', 'date', 'sales', 'sell_price']], val=val, test=test[['id', 'date', 'sales']],
                days=days, order=order, levels=levels, S=S)


def relabel_ets(preds: pd.DataFrame, order: dict) -> pd.DataFrame:
    """Undo the June ETS+MinT id permutation (see module docstring)."""
    n = len(order['bottom'])
    true_id = dict(zip(order['bottom'], order['all'][-n:]))
    out = preds.copy()
    out['series_id'] = out['series_id'].map(true_id)
    return out


def level_table(ctx: dict, preds: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    res = compute_wrmsse(ctx['train'], ctx['test'], preds, ctx['S'], ctx['order'], ctx['levels'])
    bottom = ctx['order']['bottom']
    test_dates = sorted(ctx['test']['date'].unique())
    S = ctx['S'].toarray()
    y = S @ _build_matrix(ctx['test'], 'id', 'date', 'sales', bottom, test_dates)
    pc = preds.rename(columns={'series_id': 'id', 'point_forecast': 'sales'})
    f = S @ np.clip(_build_matrix(pc, 'id', 'date', 'sales', bottom, test_dates), 0, None)
    idx = {s: i for i, s in enumerate(ctx['order']['all'])}
    rows = []
    for lvl in sorted(ctx['levels'], key=lambda k: int(k.split('_')[1])):
        ii = [idx[s] for s in ctx['levels'][lvl]]
        ys, fs = y[ii].sum(axis=1), f[ii].sum(axis=1)
        ratio = np.divide(fs, ys, out=np.full_like(fs, np.nan), where=ys > 0)
        rows.append({'level': lvl, 'n': len(ii), 'wrmsse_level': res['per_level'][lvl],
                     'vol_ratio_level': fs.sum() / ys.sum(),
                     'median_series_ratio': float(np.nanmedian(ratio)),
                     'min_series_ratio': float(np.nanmin(ratio)),
                     'max_series_ratio': float(np.nanmax(ratio))})
    fp = phase_fingerprint(y[0], f[0], 7)
    return dict(res=res, total_actual=y[0], total_forecast=f[0], fingerprint=fp,
                all_actual=y, all_forecast=f), pd.DataFrame(rows)


def summarise_runs(run_dirs: list[str]) -> pd.DataFrame:
    """One row per rerun_baseline.py output dir: WRMSSE, volume ratio, fingerprint.

    Volume ratio and fingerprint are over the bottom ids the run forecast (its
    subset total), so department-subset runs are comparable with each other.
    """
    ctx = load_context()
    test = ctx['test']
    rows = []
    for d in run_dirs:
        d = Path(d)
        fc = next(d.glob('*_forecasts.csv'), None)
        if fc is None or not (d / 'results.csv').exists():
            continue
        res = pd.read_csv(d / 'results.csv').iloc[0]
        p = pd.read_csv(fc, parse_dates=['date'])
        ids = set(p['series_id'])
        a = test[test['id'].isin(ids)].groupby('date')['sales'].sum().sort_index()
        f = p.groupby('date')['point_forecast'].sum().reindex(a.index, fill_value=0.0)
        fp = phase_fingerprint(a.to_numpy(float), f.to_numpy(float), 7)
        rows.append({'run': d.name, 'wrmsse': res['wrmsse'], 'level_1': res['Level_1'],
                     'level_12': res['Level_12'], 'vol_ratio': f.sum() / a.sum(),
                     'corr_shift0': fp['corr_shift0'], 'best_shift': fp['best_shift'],
                     'runtime_s': res['runtime_s']})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summarise', nargs='*', default=None,
                    help='rerun_baseline.py output dirs to tabulate (instead of --forecasts)')
    ap.add_argument('--forecasts')
    ap.add_argument('--relabel-ets', action='store_true')
    ap.add_argument('--shift-days', type=int, default=0,
                    help='shift forecast dates by K days before scoring (alignment check)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    if args.summarise is not None:
        tab = summarise_runs(args.summarise)
        print(tab.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
        if args.out:
            tab.to_csv(args.out, index=False)
        return
    if not args.forecasts:
        ap.error('--forecasts or --summarise is required')
    ctx = load_context()
    preds = pd.read_csv(args.forecasts, parse_dates=['date'])
    test_dates = sorted(ctx['test']['date'].unique())
    fd = sorted(preds['date'].unique())
    print(f"forecast dates {fd[0].date()}..{fd[-1].date()} ({len(fd)}); "
          f"test dates {pd.Timestamp(test_dates[0]).date()}..{pd.Timestamp(test_dates[-1]).date()}")
    missing = set(ctx['order']['bottom']) - set(preds['series_id'])
    print(f"bottom ids missing from forecasts: {len(missing)} {sorted(missing)[:6]}")
    if args.relabel_ets:
        preds = relabel_ets(preds, ctx['order'])
    if args.shift_days:
        preds = preds.assign(date=preds['date'] + pd.Timedelta(days=args.shift_days))

    out, tab = level_table(ctx, preds)
    print(f"WRMSSE {out['res']['wrmsse']:.4f}  bottom mean RMSSE {out['res']['mean_rmsse']:.4f}")
    print(tab.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print('store-total fingerprint:', out['fingerprint'])
    print('total actual  :', np.round(out['total_actual']).astype(int).tolist())
    print('total forecast:', np.round(out['total_forecast']).astype(int).tolist())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
