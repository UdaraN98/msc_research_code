import os
import json
import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import sparse

logger = logging.getLogger(__name__)

M5_LEVELS = [
    [],                          # Level 1: Total
    ['state_id'],                # Level 2: State
    ['store_id'],                # Level 3: Store
    ['cat_id'],                  # Level 4: Category
    ['dept_id'],                 # Level 5: Department
    ['state_id', 'cat_id'],      # Level 6: State-Category
    ['state_id', 'dept_id'],     # Level 7: State-Department
    ['store_id', 'cat_id'],      # Level 8: Store-Category
    ['store_id', 'dept_id'],     # Level 9: Store-Department
    ['item_id'],                 # Level 10: Item
    ['item_id', 'state_id'],     # Level 11: Item-State
    ['item_id', 'store_id']      # Level 12: Item-Store (Bottom level)
]

STORES_DIR = 'data/processed/stores'


def store_processed_dir(store: str) -> str:
    """Processed-data directory of one non-default M5 store."""
    if not re.fullmatch(r'(CA|TX|WI)_[1-4]', store):
        raise ValueError(f'not an M5 store id: {store!r}')
    return f'{STORES_DIR}/{store}'


def prepare_hierarchy(raw_dir: str, processed_dir: str, stores: list):
    """
    Reads sales_train_evaluation, filters by stores, builds hierarchy.
    Creates S matrix and series ordering. Skips if artifacts already exist.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Cache check — skip if already built
    cache_files = ["S_matrix.npz", "hierarchy_levels.json", "series_ordering.json"]
    if all((processed_dir / f).exists() for f in cache_files):
        logger.info("Hierarchy artifacts already exist. Skipping hierarchy build.")
        return

    sales_path = raw_dir / "sales_train_evaluation.csv"
    if not sales_path.exists():
        raise FileNotFoundError(f"{sales_path} not found. Run download first.")

    logger.info(f"Loading {sales_path}...")
    df = pd.read_csv(sales_path)

    logger.info(f"Filtering for stores: {stores}...")
    df = df[df['store_id'].isin(stores)].copy()

    id_cols = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id']

    # Standardize 'id' to item_id + store_id (no evaluation suffix)
    df['id'] = df['item_id'] + '_' + df['store_id']

    # Bottom-level series list (stable order)
    bottom_series = df['id'].tolist()
    bottom_idx = {sid: i for i, sid in enumerate(bottom_series)}
    num_bottom = len(bottom_series)

    logger.info(f"Building S matrix for {num_bottom} bottom-level series...")

    row_idx = 0
    row_indices = []
    col_indices = []
    values = []
    all_series_ids = []
    level_series_map = {}

    for level_idx, group_cols in enumerate(M5_LEVELS):
        level_num = level_idx + 1

        if len(group_cols) == 0:
            # Total aggregate
            series_name = "Total"
            all_series_ids.append(series_name)
            level_series_map[f"Level_{level_num}"] = [series_name]
            for col in range(num_bottom):
                row_indices.append(row_idx)
                col_indices.append(col)
                values.append(1.0)
            row_idx += 1
        else:
            # Group by hierarchy columns, iterate in sorted order for stability
            grouped = df[group_cols + ['id']].groupby(group_cols, sort=True)
            level_ids = []
            for name, group in grouped:
                series_name = "_".join([str(x) for x in name]) if isinstance(name, tuple) else str(name)
                level_ids.append(series_name)
                all_series_ids.append(series_name)
                for b_id in group['id']:
                    c_idx = bottom_idx[b_id]
                    row_indices.append(row_idx)
                    col_indices.append(c_idx)
                    values.append(1.0)
                row_idx += 1
            level_series_map[f"Level_{level_num}"] = level_ids

    S = sparse.csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(row_idx, num_bottom)
    )

    logger.info(f"S matrix shape: {S.shape} — {S.shape[0]} series, {S.shape[1]} bottom-level")

    sparse.save_npz(processed_dir / "S_matrix.npz", S)

    with open(processed_dir / "hierarchy_levels.json", "w") as f:
        json.dump(level_series_map, f, indent=2)

    with open(processed_dir / "series_ordering.json", "w") as f:
        json.dump({"bottom": bottom_series, "all": all_series_ids}, f, indent=2)

    logger.info("Hierarchy generation complete.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import yaml
    with open("configs/default.yaml") as f:
        config = yaml.safe_load(f)
    try:
        prepare_hierarchy(
            config['data']['raw_dir'],
            config['data']['processed_dir'],
            config['data']['stores']
        )
    except Exception as e:
        logger.error(f"Error: {e}")
