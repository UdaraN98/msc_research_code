"""
Build the processed data of one or more M5 stores for the stride study.

  python scripts/prepare_store.py TX_1 WI_1

Writes data/processed/stores/<STORE>/ (features.parquet, S_matrix.npz,
hierarchy_levels.json, series_ordering.json) with the same code that built the
CA_1 data in data/processed/.  Existing files are kept, so it is safe to re-run.
Then: STORE=TX_1 ./scripts/run_stride_study.sh
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m5_baselines.data.hierarchy import prepare_hierarchy, store_processed_dir
from m5_baselines.features.engineering import create_features

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for store in sys.argv[1:]:
        out = store_processed_dir(store)
        prepare_hierarchy('data/raw', out, [store])
        create_features('data/raw', out, [store], horizon=28)
