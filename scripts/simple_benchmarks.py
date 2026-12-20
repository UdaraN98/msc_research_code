"""
Simple benchmarks on M5 (IJF round 3, item I1). CPU only; nothing is trained by
gradient descent.

For every store and window, two item-level forecasts of the 28 test days:
  - snaive: weekly seasonal naive, the last 7 observed days repeated;
  - ets:    statsforecast AutoETS, season length 7, model chosen per series by
            AICc (the package default).
Both are fitted on all history before the test window (train + validation), the
same history the deep models' forecasts condition on. Forecasts are clipped at
zero, as the deep models' are. AutoETS is not fitted to series with fewer than
21 observations (a few items per store that started selling shortly before the
window); they get the seasonal-naive forecast, counted in n_fallback. A series with no history before the test
window is forecast as zero. Bottom-level forecasts are scored with the same
function, summing matrix, ordering and training split as the deep models
(compute_wrmsse with the store's S, series_ordering and hierarchy_levels; scale
and weights from the training split), so the WRMSSE is directly comparable.

  .venv/bin/python scripts/simple_benchmarks.py                  # all stores, O1 O2
  .venv/bin/python scripts/simple_benchmarks.py --stores CA_1 --origins O1

Writes artifacts/stride_study/simple_benchmarks.csv (one row per store, window
and method, with per-level WRMSSE) and simple_benchmarks.md. Rows already in
the CSV are skipped, so the script can be restarted.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from m5_baselines.data.hierarchy import store_processed_dir   # noqa: E402
from m5_baselines.data.splits import rolling_origin_split     # noqa: E402
from m5_baselines.evaluation.metrics import compute_wrmsse    # noqa: E402

STORES = ['CA_1', 'CA_2', 'CA_3', 'CA_4', 'TX_1', 'TX_2', 'TX_3', 'WI_1', 'WI_2', 'WI_3']
OUT = ROOT / 'artifacts/stride_study/simple_benchmarks.csv'
MIN_ETS_OBS = 3 * 7                # fewer observations: seasonal-naive fallback


def load(store, base):
    proc = ROOT / (base['data']['processed_dir'] if store == 'CA_1' else store_processed_dir(store))
    f = pd.read_parquet(proc / 'features.parquet')
    f['date'] = pd.to_datetime(f['date'])
    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.load(open(proc / 'series_ordering.json'))
    levels = json.load(open(proc / 'hierarchy_levels.json'))
    return f, S, order, levels


def snaive(hist: pd.DataFrame, test_dates, h: int) -> pd.DataFrame:
    last = hist.sort_values('date').groupby('id').tail(7)
    out = []
    for sid, g in last.groupby('id'):
        g = g.sort_values('date')
        # the value for test date t is the last observation on the same weekday
        by_wd = dict(zip(g['date'].dt.dayofweek, g['sales']))
        out.append(pd.DataFrame({'series_id': sid, 'date': test_dates,
                                 'point_forecast': [by_wd.get(d.dayofweek, 0.0) for d in test_dates]}))
    return pd.concat(out, ignore_index=True)


def ets(hist: pd.DataFrame, test_dates, h: int, n_jobs: int) -> pd.DataFrame:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    # AutoETS needs more than two seasons of data; shorter series (a handful per
    # store, items that started selling just before the window) fall back to
    # seasonal naive, and the count is recorded
    n = hist.groupby('id').size()
    short = set(n[n < MIN_ETS_OBS].index)
    df = hist[~hist['id'].isin(short)].rename(
        columns={'id': 'unique_id', 'date': 'ds', 'sales': 'y'})[['unique_id', 'ds', 'y']]
    sf = StatsForecast(models=[AutoETS(season_length=7)], freq='D', n_jobs=n_jobs)
    fc = sf.forecast(df=df, h=h)
    fc = fc.reset_index() if 'unique_id' not in fc.columns else fc
    if not set(pd.to_datetime(fc['ds'])) <= set(test_dates):
        raise ValueError('ETS forecast dates do not match the test window')
    fc = fc.rename(columns={'unique_id': 'series_id', 'ds': 'date', 'AutoETS': 'point_forecast'})[
        ['series_id', 'date', 'point_forecast']]
    if short:
        fc = pd.concat([fc, snaive(hist[hist['id'].isin(short)], test_dates, h)], ignore_index=True)
    return fc, len(short)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--stores', nargs='+', default=STORES)
    ap.add_argument('--origins', nargs='+', default=['O1', 'O2'])
    ap.add_argument('--methods', nargs='+', default=['snaive', 'ets'])
    ap.add_argument('--n-jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    base = yaml.safe_load(open(ROOT / 'configs/default.yaml'))
    h = int(base['forecast']['horizon'])
    done = set()
    if OUT.exists():
        prev = pd.read_csv(OUT)
        done = set(zip(prev.store, prev.origin, prev.method))
    for store in a.stores:
        f, S, order, levels = load(store, base)
        for origin in a.origins:
            tr, va, te, _ = rolling_origin_split(f, h, origin)
            hist = pd.concat([tr, va])[['id', 'date', 'sales']]
            test_dates = sorted(te['date'].unique())
            assert len(test_dates) == h
            for method in a.methods:
                if (store, origin, method) in done:
                    continue
                t0 = time.time()
                if method == 'snaive':
                    p, n_fallback = snaive(hist, test_dates, h), 0
                else:
                    p, n_fallback = ets(hist, test_dates, h, a.n_jobs)
                p['point_forecast'] = p['point_forecast'].clip(lower=0).fillna(0.0)
                missing = set(hist['id']) - set(p['series_id'])
                if missing:
                    raise ValueError(f'{store} {origin} {method}: {len(missing)} series without a forecast')
                # a series with no history before the test window gets 0, as does any
                # series absent from the features; compute_wrmsse fills those with 0,
                # which is also how the deep models' missing series are scored
                r = compute_wrmsse(tr[['id', 'date', 'sales', 'sell_price']], te[['id', 'date', 'sales']],
                                   p, S, order, levels)
                row = dict(store=store, origin=origin, method=method, wrmsse=r['wrmsse'],
                           n_series=p['series_id'].nunique(), n_fallback=n_fallback, seconds=round(time.time() - t0, 1),
                           **{k: v for k, v in r['per_level'].items()})
                pd.DataFrame([row]).to_csv(OUT, mode='a', header=not OUT.exists(), index=False)
                print(f'{store} {origin} {method}: WRMSSE {r["wrmsse"]:.4f} ({row["seconds"]} s)', flush=True)
    d = pd.read_csv(OUT)
    t = d.pivot_table(index='store', columns=['method', 'origin'], values='wrmsse')
    t[('mean', 'snaive')] = d[d.method == 'snaive'].groupby('store').wrmsse.mean()
    if (d.method == 'ets').any():
        t[('mean', 'ets')] = d[d.method == 'ets'].groupby('store').wrmsse.mean()
    lines = ['# Simple benchmarks on M5 (item level, WRMSSE)', '',
             'Generated by `scripts/simple_benchmarks.py`. Seasonal naive (weekly) and '
             'AutoETS (season 7), fitted on all history before the test window, scored '
             'with the deep models\' WRMSSE (same S, weights and scale).', '',
             t.round(4).to_markdown(), '',
             'Mean over stores and windows:', '',
             d.groupby('method').wrmsse.agg(['mean', 'min', 'max', 'count']).round(4).to_markdown(), '']
    OUT.with_suffix('.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
