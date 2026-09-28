#!/usr/bin/env python
"""Quantify the hierarchy degeneracy of the configured subset.

On a single store the M5 12-level hierarchy is not 12 independent levels: with
one state and one store, Total == CA == CA_1 as time series, and the three
item-granularity levels coincide likewise. Since WRMSSE averages over the 12
declared levels, each duplicated group is counted three times, so a group's
share of the metric is (group size in levels) / 12 regardless of how few
distinct series it contains.

This prints the exact figures the thesis limitations section needs. Compares
series by VALUE, not by id -- the ids differ between duplicated levels, which is
why an id-based check finds nothing.

    uv run python scripts/describe_hierarchy.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse


def main() -> int:
    config = yaml.safe_load(open('configs/default.yaml'))
    proc = Path(config['data']['processed_dir'])
    stores = config['data']['stores']

    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.load(open(proc / 'series_ordering.json'))
    levels = json.load(open(proc / 'hierarchy_levels.json'))

    f = pd.read_parquet(proc / 'features.parquet', columns=['id', 'd_int', 'sales'])
    piv = (f.pivot_table(index='id', columns='d_int', values='sales', aggfunc='sum')
             .reindex(order['bottom']).fillna(0))
    A = S @ piv.values
    idx = {s: i for i, s in enumerate(order['all'])}
    n_bottom = len(order['bottom'])

    print(f'Subset: {stores}   {n_bottom:,} bottom series   {len(order["all"]):,} total\n')

    # group levels whose aggregated series are numerically identical
    groups: dict[bytes, list[str]] = {}
    keys = sorted(levels, key=lambda k: int(k.split('_')[1]))
    for k in keys:
        rows = np.array([idx[s] for s in levels[k] if s in idx])
        groups.setdefault(np.sort(A[rows], axis=0).tobytes(), []).append(k)

    print(f'{"level":10s} {"series":>7s}')
    for k in keys:
        print(f'{k:10s} {len(levels[k]):7,}')

    print(f'\n{len(keys)} declared levels collapse to {len(groups)} numerically distinct groups:')
    for g in groups.values():
        n = len(levels[g[0]])
        share = 100 * len(g) / len(keys)
        note = '  <- a SINGLE series' if n == 1 else ''
        print(f'   {" == ".join(g):34s} {n:>6,} distinct series   '
              f'{share:.0f}% of WRMSSE{note}')

    agg_ids = [idx[s] for k, v in levels.items() if len(v) != n_bottom for s in v if s in idx]
    uniq = {A[r].tobytes() for r in agg_ids}
    print(f'\naggregate series ids: {len(agg_ids)}   numerically distinct: {len(uniq)}')
    if len(uniq) < 30:
        print(f'  {len(uniq)} distinct aggregates is very likely too few to support a '
              f'post-hoc\n  reconciliation study: reconciliation can only add value if '
              f'aggregate\n  forecasts carry information the bottom level lacks, and there '
              f'are barely\n  any aggregates here to carry it.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
