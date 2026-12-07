"""
Shared I/O for the post-hoc study scripts (stride aggregation, R2 rescoring).

The scripts are run from development worktrees while batches write their
outputs into the MAIN checkout, and `features.parquet` is git-ignored so it
exists only there.  `main_checkout_root()` finds that checkout from any
worktree (git's common dir is `<main>/.git`), so defaults work everywhere
without hard-coding a path.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
from scipy import sparse

from m5_baselines.data.splits import rolling_origin_split

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORE_COLS = ['id', 'date', 'd_int', 'sales', 'sell_price']


def main_checkout_root(start: Path | None = None) -> Path:
    """Root of the main checkout (== the repo root when not in a worktree)."""
    start = Path(start or REPO_ROOT)
    try:
        common = subprocess.run(
            ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
            cwd=start, capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent
    except (subprocess.CalledProcessError, FileNotFoundError):
        return start


def resolve_features(explicit: str | Path | None = None) -> Path:
    """features.parquet: explicit path, else this tree's, else the main checkout's."""
    if explicit:
        return Path(explicit)
    local = REPO_ROOT / 'data' / 'processed' / 'features.parquet'
    if local.exists():
        return local
    return main_checkout_root() / 'data' / 'processed' / 'features.parquet'


def load_hierarchy(proc_dir: str | Path):
    proc = Path(proc_dir)
    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.load(open(proc / 'series_ordering.json'))
    levels = json.load(open(proc / 'hierarchy_levels.json'))
    return S, order, levels


def load_features(path: str | Path) -> pd.DataFrame:
    f = pd.read_parquet(path, columns=SCORE_COLS)
    f['date'] = pd.to_datetime(f['date'])
    return f


def origin_frames(features: pd.DataFrame, horizon: int, origin: str) -> dict:
    """Exactly the frames scripts/train_stage1.py scored with at `origin`.

    train_bottom: bottom-level train split (strictly before val), the WRMSSE
    scale and dollar-weight history; test_bottom: the origin's test window.
    history_len: train+val rows per series, i.e. where each series' inference
    context ends (predict() uses train+val as history).
    """
    train, val, test, days = rolling_origin_split(features, horizon, origin)
    history_len = (pd.concat([train[['id']], val[['id']]])
                   .groupby('id').size())
    return {'train_bottom': train[['id', 'date', 'sales', 'sell_price']],
            'test_bottom': test[['id', 'date', 'sales']],
            'days': days, 'history_len': history_len}
