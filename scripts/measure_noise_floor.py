"""
Measure the Stage-2 noise floor and test reproducibility of the published ablation.

`wrmsse` and `levelwise_wls` are algebraically identical on this data (0 of
9,180 series hit the clip that separates them). The published ablation reports
them 28% apart (0.9038 vs 1.16415). This script reproduces the published
conditions — original pre-phase-fix weights, configs/default.yaml, same Stage-2
settings — and runs:

  A. wrmsse            }  identical objectives; any gap is noise
  B. levelwise_wls     }
  C. wrmsse (repeat)   -> same objective twice: tests determinism directly

If A == B == C, the harness is deterministic and the published spread is
irreproducible. If they differ, the spread size is the noise floor, and no
ranking in the ablation separated by less than it means anything.
"""
import argparse, copy, json, logging, sys, time
from pathlib import Path

import pandas as pd
import yaml
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mamba_recon import MambaDiffReconModel
from m5_baselines.models.ssm_base import set_seed
from run_mamba_ablation import _load_weights, _copy_model_state, _to_series_df

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--weights', default='artifacts/seed_42/mamba_global_weights.pt')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--reseed-per-variant', action='store_true',
                    help='re-seed before each variant (the ablation does NOT)')
    ap.add_argument('--out', default='artifacts/noise_floor.csv')
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    proc = Path(config['data']['processed_dir'])
    horizon = int(config['forecast']['horizon'])

    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.load(open(proc / 'series_ordering.json'))
    lv = json.load(open(proc / 'hierarchy_levels.json'))
    f = pd.read_parquet(proc / 'features.parquet')
    f['date'] = pd.to_datetime(f['date'])
    mx = int(f['d_int'].max())
    td = list(range(mx - horizon + 1, mx + 1))
    vd = list(range(mx - 2 * horizon + 1, mx - horizon + 1))
    test, val, train = f[f.d_int.isin(td)], f[f.d_int.isin(vd)], f[~f.d_int.isin(td + vd)]
    trb = train[['id', 'date', 'sales', 'sell_price']]
    tb = test[['id', 'date', 'sales']]
    ts, vs = _to_series_df(train), _to_series_df(val)

    # Mirror the ablation: seed ONCE, then run variants in sequence.
    set_seed(args.seed)
    base = MambaGlobalModel(config)
    _load_weights(base, Path(args.weights), train, val)

    runs = [('A_wrmsse', 'wrmsse'),
            ('B_levelwise_wls', 'levelwise_wls'),
            ('C_wrmsse_repeat', 'wrmsse')]

    rows = []
    for label, method in runs:
        if args.reseed_per_variant:
            set_seed(args.seed)
        t0 = time.perf_counter()
        cfg_v = copy.deepcopy(config)
        cfg_v.setdefault('models', {})['mamba_recon'] = {
            'enabled': True, 'pre_epochs': 0, 'recon_epochs': 10,
            'recon_method': method,
        }
        mv = MambaDiffReconModel(cfg_v)
        _copy_model_state(base, mv)
        mv.fit(ts, val_df=vs, S_matrix=S, series_order=order, hierarchy_levels=lv)
        pr = mv.predict(test)
        r = compute_wrmsse(train_bottom=trb, test_bottom=tb, pred_bottom=pr,
                           S=S, series_order=order, hierarchy_levels=lv)
        rows.append({'run': label, 'method': method,
                     'wrmsse': round(r['wrmsse'], 5),
                     'Level_1': round(r['per_level']['Level_1'], 5),
                     'Level_10': round(r['per_level']['Level_10'], 5),
                     'seconds': round(time.perf_counter() - t0, 1)})
        log.info(f'  {label:18s} ({method}) WRMSSE={r["wrmsse"]:.5f}')

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print('\n' + df.to_string(index=False))
    a, b, c = (float(df.loc[df.run == k, 'wrmsse'].iloc[0])
               for k in ('A_wrmsse', 'B_levelwise_wls', 'C_wrmsse_repeat'))
    print(f'\nidentical objectives  A vs B : |{a:.5f} - {b:.5f}| = {abs(a-b):.5f}')
    print(f'same objective twice  A vs C : |{a:.5f} - {c:.5f}| = {abs(a-c):.5f}')
    print(f'\npublished spread for the same pair: |0.90380 - 1.16415| = 0.26035')
    floor = max(abs(a - b), abs(a - c))
    print(f'measured noise floor: {floor:.5f}')
    if floor < 1e-4:
        print('=> harness is DETERMINISTIC; the published 0.26 spread is irreproducible.')
    else:
        print(f'=> any published ranking separated by < {floor:.5f} WRMSSE is noise.')


if __name__ == '__main__':
    main()
