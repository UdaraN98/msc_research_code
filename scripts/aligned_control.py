"""
Phase-aligned control for the M5 stride study (inference only, no retraining).

Question (review point 2): is the stride-7 penalty, and the seed dependence of
the covariate effect, a property of OFF-PHASE forecasts only?  Prop. 2 / Cor. 1
predict that a stride-7 model forecasting from a context that ends on a
TRAINED phase (delta = 0) does not depend on the unidentified constants, so its
covariate effect should be seed-stable, and most of the stride penalty should
disappear.

For every trained stride-7 Mamba run this script rebuilds the model from its
weights (as scripts/analyse_covariate_mechanism.py does) and re-forecasts with
inference.phase_aligned = True: the context is trimmed by
delta = (len(history) - SEQ_LEN) mod 7 days so that it ends on the phase every
training window ended on, and test day i is read from output slot i + delta.
The last delta test days then have no forecast, so EVERY cell (aligned s7,
unaligned s7 and s5 from their saved CSVs) is scored on the same first
H - delta test days.  The aligned forecast also loses delta days of recency,
which biases the comparison AGAINST the aligned model.

Read-only on --stride-root.  CPU by default.

  .venv/bin/python scripts/aligned_control.py --stride-root artifacts/stride
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
ap.add_argument('--stride-root', default='artifacts/stride')
ap.add_argument('--out', default='artifacts/stride_study/aligned_control.md')
ap.add_argument('--origins', nargs='+', default=['O1', 'O2'])
ap.add_argument('--base-config', default='configs/default.yaml')
ap.add_argument('--device', default='cpu')
ap.add_argument('--threads', type=int, default=4)
args = ap.parse_args()
os.environ['M5_DEVICE'] = args.device

import numpy as np                                     # noqa: E402
import pandas as pd                                    # noqa: E402
import torch                                           # noqa: E402
import yaml                                            # noqa: E402
from scipy import sparse                               # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from m5_baselines.data.splits import rolling_origin_split   # noqa: E402
from m5_baselines.evaluation.metrics import compute_wrmsse  # noqa: E402
from m5_baselines.models.mamba_global import MambaGlobalModel  # noqa: E402
from m5_baselines.models.ssm_base import SEQ_LEN            # noqa: E402
from m5_baselines.phase_lock import phase_fingerprint       # noqa: E402
from run_mamba_ablation import _deep_merge                  # noqa: E402

torch.set_num_threads(args.threads)
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s')
log = logging.getLogger('aligned')
logging.getLogger('m5_baselines').setLevel(logging.WARNING)
MODEL = 'mamba_global'
CELLS = ['s7_nocov', 's7_cov', 's5_nocov', 's5_cov']


class Data:
    def __init__(self, config):
        proc = ROOT / config['data']['processed_dir']
        self.f = pd.read_parquet(proc / 'features.parquet')
        self.f['date'] = pd.to_datetime(self.f['date'])
        self.H = int(config['forecast']['horizon'])
        self.S = sparse.load_npz(proc / 'S_matrix.npz')
        self.order = json.load(open(proc / 'series_ordering.json'))
        self.levels = json.load(open(proc / 'hierarchy_levels.json'))
        self._c = {}

    def split(self, origin):
        if origin not in self._c:
            tr, va, te, _ = rolling_origin_split(self.f, self.H, origin)
            self._c[origin] = (tr, va, te)
        return self._c[origin]

    def score(self, origin, preds, days):
        tr, va, te = self.split(origin)
        preds = preds.copy()
        preds['date'] = pd.to_datetime(preds['date'])
        preds = preds[preds['date'].isin(days)]
        act = te[te['date'].isin(days)][['id', 'date', 'sales']]
        r = compute_wrmsse(tr[['id', 'date', 'sales', 'sell_price']], act, preds,
                           self.S, self.order, self.levels)
        tot_a = act.groupby('date')['sales'].sum().sort_index().to_numpy()
        tot_f = preds.groupby('date')['point_forecast'].sum().sort_index().to_numpy()
        fp = phase_fingerprint(tot_a, tot_f, 7)
        return r['wrmsse'], r['per_level']['Level_1'], fp['best_shift']


def rebuild(run_dir, summary, data, base):
    config = _deep_merge(base, yaml.safe_load(open(ROOT / summary['config'])))
    m = MambaGlobalModel(config)
    m._build_train_tensors = lambda rows: (None, None, None, None)
    m._build_val_tensors = lambda combined, val_df: (None, None)
    m._train_loop = lambda *a, **k: None
    tr, va, te = data.split(summary['origin'])
    m.fit(tr, val_df=va)
    state = torch.load(run_dir / f'{MODEL}_weights.pt', map_location='cpu', weights_only=False)
    for k in ('input_mode', 'loss_type', 'tweedie_p'):
        if k in state:
            setattr(m, k, state[k])
    assert m.input_mode == 'raw'
    m.scales_ = state['scales_']
    m.net = m._build_network().to(m.device)
    m.net.load_state_dict(state['state_dict'])
    m.net.eval()
    return m


def main():
    t0 = time.time()
    base = yaml.safe_load(open(ROOT / args.base_config))
    data = Data(base)
    root = Path(args.stride_root)
    rows = []
    for origin in args.origins:
        tr, va, te = data.split(origin)
        test_days = sorted(te['date'].unique())
        hist_len = tr['date'].nunique() + va['date'].nunique()
        delta = (hist_len - SEQ_LEN) % 7
        days = test_days[:len(test_days) - delta]
        log.info(f'{origin}: delta = {delta}; scoring the first {len(days)} test days')
        for cell in CELLS:
            for run_dir in sorted((root / origin / cell).glob('seed_*')):
                sp = run_dir / 'stage1_summary.json'
                if not sp.exists():
                    continue
                s = json.loads(sp.read_text())
                seed = int(run_dir.name[5:])
                saved = pd.read_csv(run_dir / f'{MODEL}_forecasts.csv')
                w, l1, sh = data.score(origin, saved, days)
                row = dict(origin=origin, cell=cell, seed=seed, delta=delta,
                           wrmsse_full28=s['wrmsse'], wrmsse_unaligned=w,
                           l1_unaligned=l1, shift_unaligned=sh)
                if cell.startswith('s7'):
                    m = rebuild(run_dir, s, data, base)
                    m.phase_aligned_predict = True
                    p = m.predict(te)
                    w2, l12, sh2 = data.score(origin, p, days)
                    row.update(wrmsse_aligned=w2, l1_aligned=l12, shift_aligned=sh2)
                else:
                    row.update(wrmsse_aligned=w, l1_aligned=l1, shift_aligned=sh)
                rows.append(row)
                log.info(f'  {origin} {cell} seed {seed}: unaligned {w:.4f}  '
                         f'aligned {row["wrmsse_aligned"]:.4f}  shift {row["shift_aligned"]}')
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix('.csv'), index=False)

    piv = df.pivot_table(index=['origin', 'seed'], columns='cell', values='wrmsse_aligned')
    eff = pd.DataFrame({
        'cov_effect_s7_aligned': piv.get('s7_cov') - piv.get('s7_nocov'),
        'cov_effect_s5': piv.get('s5_cov') - piv.get('s5_nocov'),
        'stride_effect_nocov_aligned': piv.get('s7_nocov') - piv.get('s5_nocov'),
        'stride_effect_cov_aligned': piv.get('s7_cov') - piv.get('s5_cov'),
    }).reset_index()
    pu = df.pivot_table(index=['origin', 'seed'], columns='cell', values='wrmsse_unaligned')
    eff['cov_effect_s7_unaligned'] = (pu.get('s7_cov') - pu.get('s7_nocov')).to_numpy()
    seed_sd = eff.groupby('seed').mean(numeric_only=True).std(ddof=1)

    text = ['# Phase-aligned control (M5 Mamba, inference only)', '',
            f'Scored on the first H − δ test days of each origin (δ = (T − L) mod 7). '
            'Aligned = stride-7 weights forecasting from a context trimmed to a trained '
            'phase; s5 cells are their saved forecasts on the same days.', '',
            '## Runs', '',
            df.to_markdown(index=False, floatfmt='.4f'), '',
            '## Effects (Δ WRMSSE)', '',
            eff.to_markdown(index=False, floatfmt='.4f'), '',
            '## Across-seed SD of each effect (seed-level, origins averaged)', '',
            seed_sd.to_frame('sd').to_markdown(floatfmt='.4f'), '',
            f'Runtime {time.time() - t0:.0f}s.', '']
    out.write_text('\n'.join(text))
    print('\n'.join(text[text.index('## Effects (Δ WRMSSE)'):]))


if __name__ == '__main__':
    main()
