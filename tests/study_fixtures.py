"""Tiny synthetic M5-like store for the study-script tests.

Six bottom series + a store total, daily, with a strong weekly profile, laid
out exactly like data/processed (features.parquet with d_int, S_matrix.npz,
series_ordering.json, hierarchy_levels.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

N_DAYS = 240            # (240 - 56 - 56) mod 7 = 2: O1/O2 stride-7 offset is 2, as in M5
HORIZON = 28
PROFILE = np.array([4673, 4088, 3982, 3930, 4690, 5994, 6151], float) / 4000
BOTTOM = [f'FOODS_1_{i:03d}_CA_1' for i in range(6)]


def hierarchy():
    order = {'bottom': BOTTOM, 'all': ['Total'] + BOTTOM}
    S = sparse.csr_matrix(np.vstack([np.ones((1, len(BOTTOM))), np.eye(len(BOTTOM))]))
    levels = {'Level_1': ['Total'], 'Level_12': BOTTOM}
    return S, order, levels


def features(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2015-01-01', periods=N_DAYS, freq='D')
    d_int = np.arange(1, N_DAYS + 1)
    rows = []
    for i, b in enumerate(BOTTOM):
        mu = (3 + 2 * i) * PROFILE[d_int % 7]
        rows.append(pd.DataFrame({'id': b, 'date': dates, 'd_int': d_int,
                                  'sales': rng.poisson(mu).astype(float),
                                  'sell_price': 1.0 + 0.5 * i}))
    return pd.concat(rows, ignore_index=True)


def expected_level(feats: pd.DataFrame) -> pd.Series:
    """The noise-free mean, keyed like feats rows."""
    idx = feats['id'].map({b: i for i, b in enumerate(BOTTOM)})
    return (3 + 2 * idx) * PROFILE[feats['d_int'] % 7]


def write_proc_dir(path: Path, feats: pd.DataFrame | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    S, order, levels = hierarchy()
    sparse.save_npz(path / 'S_matrix.npz', S)
    json.dump(order, open(path / 'series_ordering.json', 'w'))
    json.dump(levels, open(path / 'hierarchy_levels.json', 'w'))
    (features() if feats is None else feats).to_parquet(path / 'features.parquet')
    return path


def forecast(feats: pd.DataFrame, test_days, rotate: int = 0, scale: float = 1.0,
             noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Mean forecast over `test_days`, optionally phase-rotated by `rotate` days
    (a positional model whose context ends `rotate` days past its trained phase),
    scaled, and with day-varying noise."""
    rng = np.random.default_rng(seed)
    t = feats[feats['d_int'].isin(test_days)].sort_values(['id', 'd_int']).copy()
    t['mu'] = expected_level(t).to_numpy() * scale
    out = []
    for sid, g in t.groupby('id', sort=False):
        mu = np.roll(g['mu'].to_numpy(), rotate)
        out.append(pd.DataFrame({'series_id': sid, 'date': g['date'].to_numpy(),
                                 'point_forecast': np.clip(
                                     mu + rng.normal(0, noise, len(mu)), 0, None)}))
    return pd.concat(out, ignore_index=True)
