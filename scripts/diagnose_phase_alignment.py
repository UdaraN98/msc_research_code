"""
Phase-0 diagnostic: quantify the weekly-phase bug in the SSM forecasters.

Training windows are generated at a fixed STRIDE (7), so every window's
context ends at the same residue mod 7.  With no calendar features in the
SSM input, the network encodes day-of-week *positionally* — output slot j
maps to a fixed weekday.  At inference the context ends at residue
(len(history) - SEQ_LEN) % STRIDE, rotating the entire weekly pattern.

This script measures the cost two ways, without retraining:

  A. Re-predict `mamba_global` from cached Stage-1 weights with the phase
     trim on and off, scoring both on the common test days.  Because the
     trim moves context_end back, the aligned run loses the last
     `slot_offset` horizon days, so both arms are scored on the same
     truncated window for a fair comparison.

  B. For every cached variant forecast, report the circular shift that
     maximises correlation with the actual store total.  A non-zero best
     shift is the fingerprint of the bug; variants whose best shift is
     closer to 0 than mamba_global's were partly compensating for it.

Usage:
    uv run python scripts/diagnose_phase_alignment.py --seed 42
"""
import argparse, json, logging, sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.ssm_base import set_seed, SEQ_LEN, STRIDE

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)


# Reuse the ablation script's checkpoint loader so this diagnostic can never
# drift from how the cached weights were actually written.
from run_mamba_ablation import _load_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--artifacts-dir', default='artifacts')
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    set_seed(args.seed)

    proc = Path(config['data']['processed_dir'])
    horizon = int(config['forecast']['horizon'])
    art = Path(args.artifacts_dir) / f'seed_{args.seed}'

    S_matrix = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.load(open(proc / 'series_ordering.json'))
    hierarchy_levels = json.load(open(proc / 'hierarchy_levels.json'))

    log.info('Loading features …')
    features_df = pd.read_parquet(proc / 'features.parquet')
    features_df['date'] = pd.to_datetime(features_df['date'])

    max_day = int(features_df['d_int'].max())
    test_days = list(range(max_day - horizon + 1, max_day + 1))
    val_days = list(range(max_day - 2 * horizon + 1, max_day - horizon + 1))
    test_df = features_df[features_df['d_int'].isin(test_days)].copy()
    val_df = features_df[features_df['d_int'].isin(val_days)].copy()
    train_df = features_df[~features_df['d_int'].isin(test_days + val_days)].copy()

    train_bottom = train_df[['id', 'date', 'sales', 'sell_price']].copy()
    test_bottom = test_df[['id', 'date', 'sales']].copy()

    n_hist = train_df['d_int'].nunique() + val_df['d_int'].nunique()
    slot_offset = (n_hist - SEQ_LEN) % STRIDE
    log.info(f'history={n_hist} SEQ_LEN={SEQ_LEN} STRIDE={STRIDE} '
             f'-> phase slot_offset={slot_offset} '
             f'({horizon - slot_offset}/{horizon} horizon days usable when aligned)')

    # ── A. re-predict mamba_global with the trim off and on ───────────────
    wt = art / 'mamba_global_weights.pt'
    if not wt.exists():
        log.error(f'missing cached weights: {wt}'); sys.exit(1)

    results = {}
    preds_by_arm = {}
    for arm, aligned in [('baseline (as published)', False), ('phase-aligned', True)]:
        cfg = dict(config)
        cfg['inference'] = {'phase_aligned': aligned}
        m = MambaGlobalModel(cfg)
        _load_weights(m, wt, train_df, val_df)
        log.info(f'predicting: {arm} (phase_aligned={aligned}) …')
        p = m.predict(test_df)
        preds_by_arm[arm] = p

    # Score both arms on the SAME dates.  Use a deterministic window — the
    # first (horizon - slot_offset) test days — rather than intersecting the
    # arms' emitted dates, so a single anomalous series cannot silently widen
    # the window and leave the aligned arm scored on days it never forecast.
    all_test_dates = sorted(pd.to_datetime(test_df['date']).unique())
    common = all_test_dates[:horizon - slot_offset]
    log.info(f'scoring both arms on {len(common)} common test days '
             f'({pd.Timestamp(min(common)).date()} → {pd.Timestamp(max(common)).date()})')
    tb = test_bottom[test_bottom['date'].isin(common)]
    for arm, p in preds_by_arm.items():
        r = compute_wrmsse(
            train_bottom=train_bottom, test_bottom=tb,
            pred_bottom=p[p['date'].isin(common)],
            S=S_matrix, series_order=order, hierarchy_levels=hierarchy_levels,
        )
        results[arm] = r

    print('\n' + '=' * 78)
    print(f'A. mamba_global re-predicted from cached weights  (seed {args.seed}, '
          f'{len(common)}-day window)')
    print('=' * 78)
    print(f'{"arm":26s} {"WRMSSE":>9s} {"L1":>8s} {"L4":>8s} {"L5":>8s} {"L10":>8s}')
    for arm, r in results.items():
        pl = r['per_level']
        print(f'{arm:26s} {r["wrmsse"]:9.4f} {pl["Level_1"]:8.4f} '
              f'{pl["Level_4"]:8.4f} {pl["Level_5"]:8.4f} {pl["Level_10"]:8.4f}')
    b, a = results['baseline (as published)']['wrmsse'], results['phase-aligned']['wrmsse']
    print(f'\n  change: {b:.4f} -> {a:.4f}   ({100*(a-b)/b:+.1f}%)')

    # ── B. phase fingerprint of every cached variant ──────────────────────
    ev = pd.read_csv('data/raw/sales_train_evaluation.csv')
    stores = config['data']['stores']
    ev = ev[ev.store_id.isin(stores)]
    dcols = [c for c in ev.columns if c.startswith('d_')]
    act = ev[dcols[-horizon:]].values.sum(0).astype(float)

    print('\n' + '=' * 78)
    print('B. Phase fingerprint of cached variant forecasts (store-total correlation)')
    print('=' * 78)
    print(f'{"variant":42s} {"corr@0":>8s} {"best":>6s} {"corr@best":>10s}')
    rows = []
    for f in sorted(art.glob('*_forecasts.csv')):
        name = f.name.replace('_forecasts.csv', '')
        d = pd.read_csv(f)
        fb = d[d.series_id.str.count('_') >= 4]
        if fb.empty:
            continue
        tot = fb.groupby('date').point_forecast.sum().sort_index().values
        if len(tot) != len(act) or tot.std() == 0:
            continue
        cs = [(np.corrcoef(act, np.roll(tot, k))[0, 1], k) for k in range(-6, 7)]
        c0 = dict((k, c) for c, k in cs)[0]
        cb, kb = max(cs)
        rows.append((name, c0, kb, cb))
        print(f'{name:42s} {c0:8.2f} {kb:>6d} {cb:10.2f}')

    out = art / 'phase_diagnostic.csv'
    pd.DataFrame(rows, columns=['variant', 'corr_shift0', 'best_shift', 'corr_best']).to_csv(out, index=False)
    print(f'\nwrote {out}')
    print('best_shift == 0 means correctly phased; non-zero is the bug fingerprint.')


if __name__ == '__main__':
    main()
