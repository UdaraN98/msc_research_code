"""
Does the unidentified part of the covariate head explain the seed instability?
(Review of 19 Dec, concern 3.)  Inference only: nothing is retrained.

Every network family has the same additive output layer
    z_h = W_h . c + b_h + w_ctx . c + v . x_{t+h} + f
(c the context vector, b the per-slot bias of `head`, v the covariate weights
and f the bias of `future_head`).  In (b + f, v) this is linear with design
row [e_h | x_{t+h}].  Over the training windows a stride actually cuts, the
design has a null space N (Proposition 2: g - 1 directions beyond those that
hold at every stride).  Moving (b + f, v) along N changes no training-window
forecast, so training cannot pin that component down.

For each trained covariate run this script removes that component
    theta' = theta - N'N theta        (the minimum-norm representative)
and re-forecasts the test window.  The rest of the network is untouched, so
every training-window forecast is unchanged (checked).  If the free component
drives the seed-to-seed spread of the covariate effect, the spread should
collapse after surgery at an aliased stride and barely move at a coprime one.

  .venv/bin/python scripts/nullspace_surgery.py --runs <run dirs...> --out x.csv
  .venv/bin/python scripts/nullspace_surgery.py --discover --out x.csv  (CA_1 + stores)
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
ap.add_argument('--runs', nargs='*', default=[])
ap.add_argument('--discover', action='store_true')
ap.add_argument('--families', nargs='+',
                default=['mlp_global', 'lstm_global', 's4_global', 'patchtst_global'])
ap.add_argument('--cells', nargs='+', default=['s7_cov', 's5_cov', 's7_wd', 's5_wd'])
ap.add_argument('--stores', nargs='*', default=None, help='default: CA_1 and all others')
ap.add_argument('--out', required=True)
ap.add_argument('--device', default='cpu')
ap.add_argument('--tol', type=float, default=2e-3,
                help='max |forecast diff| allowed when reproducing the saved CSV')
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
from m5_baselines.data.hierarchy import store_processed_dir   # noqa: E402
from m5_baselines.data.splits import rolling_origin_split     # noqa: E402
from m5_baselines.evaluation.metrics import compute_wrmsse    # noqa: E402
from m5_baselines.models.ssm_base import SEQ_LEN              # noqa: E402
from run_mamba_ablation import _deep_merge                    # noqa: E402
from train_stage1 import MODELS                               # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s')
log = logging.getLogger('surgery')
logging.getLogger('m5_baselines').setLevel(logging.WARNING)

STORE_RUNS = ROOT / 'artifacts/review_runs/runs/stores'
CA1_ROOTS = [ROOT / 'artifacts/stride', ROOT / 'artifacts/stride_cuda',
             ROOT / 'artifacts/review_runs/runs']


def discover():
    out = []
    for fam in args.families:
        for cell in args.cells:
            for root in CA1_ROOTS:
                if args.stores is None or 'CA_1' in args.stores:
                    out += sorted((root / fam).glob(f'O*/{cell}/seed_*'))
            for st in sorted(STORE_RUNS.iterdir()) if STORE_RUNS.exists() else []:
                if args.stores is None or st.name in args.stores:
                    out += sorted((st / fam).glob(f'O*/{cell}/seed_*'))
    return [p for p in out if (p / 'stage1_summary.json').exists()]


class Data:
    """features, hierarchy and splits for one store (cached per origin)."""
    _cache = {}

    def __init__(self, store, base):
        proc = ROOT / (base['data']['processed_dir'] if store == 'CA_1'
                       else store_processed_dir(store))
        self.proc = proc
        f = pd.read_parquet(proc / 'features.parquet')
        f['date'] = pd.to_datetime(f['date'])
        self.f, self.h = f, int(base['forecast']['horizon'])
        self.S = sparse.load_npz(proc / 'S_matrix.npz')
        self.order = json.load(open(proc / 'series_ordering.json'))
        self.levels = json.load(open(proc / 'hierarchy_levels.json'))
        self.splits = {}

    @classmethod
    def get(cls, store, base):
        if store not in cls._cache:
            cls._cache.clear()                      # one store in memory at a time
            cls._cache[store] = cls(store, base)
        return cls._cache[store]

    def split(self, origin):
        if origin not in self.splits:
            self.splits[origin] = rolling_origin_split(self.f, self.h, origin)
        return self.splits[origin]

    def score(self, origin, preds):
        tr, va, te, _ = self.split(origin)
        r = compute_wrmsse(tr[['id', 'date', 'sales', 'sell_price']],
                           te[['id', 'date', 'sales']], preds,
                           self.S, self.order, self.levels)
        return r['wrmsse']


def rebuild(run: Path, s: dict, data: Data, base: dict):
    fam = s['model']
    config = _deep_merge(base, yaml.safe_load(open(ROOT / s['config'])))
    config.setdefault('models', {}).setdefault(fam, {})['epochs'] = s['epochs']
    m = MODELS[fam](config)
    seen = {}

    def grab(rows):
        seen['rows'] = rows
        return (None, None, None, None)
    m._build_train_tensors = grab
    m._build_val_tensors = lambda combined, val_df: (None, None)
    m._train_loop = lambda *a, **k: None
    tr, va, te, _ = data.split(s['origin'])
    m.fit(tr, val_df=va)
    st = torch.load(run / f'{fam}_weights.pt', map_location='cpu', weights_only=False)
    for k in ('input_mode', 'feature_cols', 'feat_mean_', 'feat_std_', 'loss_type', 'tweedie_p'):
        if k in st:
            setattr(m, k, st[k])
    m.scales_ = st['scales_']
    m.net = m._build_network().to(m.device)
    m.net.load_state_dict(st['state_dict'])
    m.net.eval()
    return m, seen['rows'], te


def training_design(m, rows):
    """Unique training windows' covariate blocks -> null space of [I_H | X]."""
    H = m.horizon
    firsts = set()
    for _, g in rows.groupby('id', sort=False):
        d = g['date'].sort_values().to_numpy()
        for st in m._window_starts(len(d), None):
            firsts.add(d[st + SEQ_LEN])
    firsts = sorted(firsts)
    C = m.future_cov_dim
    G = np.zeros((H + C, H + C))
    for t in firsts:
        dates = pd.date_range(pd.Timestamp(t), periods=H, freq=m.future_cov_cls.freq)
        X = np.hstack([np.eye(H), m.future_cov_.rows_for(dates.values).astype(float)])
        G += X.T @ X
    val, vec = np.linalg.eigh(G)
    N = vec[:, val < 1e-9 * val[-1]].T
    return N, len(firsts), G


def surgery(m, N, G):
    net, H = m.net, m.horizon
    C = m.future_cov_dim
    fw = net.future_head.weight.data              # (1, d_model + C)
    v = fw[0, -C:].double().numpy()
    f = float(net.future_head.bias.data[0])
    b = net.head.bias.data.double().numpy() + f
    th = np.concatenate([b, v])
    free = N.T @ (N @ th)
    th2 = th - free
    # The change leaves every training-window forecast alone: X @ free = 0.
    rms = float(np.sqrt(max(free @ G @ free, 0.0) / G[0, 0] / m.horizon))
    if rms > 1e-5:
        raise AssertionError(f'surgery moves training forecasts (rms {rms:.2e})')
    net.head.bias.data = torch.tensor(th2[:H] - f, dtype=net.head.bias.dtype)
    fw[0, -C:] = torch.tensor(th2[H:], dtype=fw.dtype)
    return float(np.linalg.norm(free)), float(np.linalg.norm(th))


def main():
    base = yaml.safe_load(open(ROOT / 'configs/default.yaml'))
    runs = [Path(r) for r in args.runs] + (discover() if args.discover else [])
    out = Path(args.out)
    done = set(pd.read_csv(out)['run']) if out.exists() else set()
    runs = [r for r in runs if str(r) not in done]
    log.info(f'{len(runs)} runs to do ({len(done)} already in {out})')
    runs.sort(key=lambda r: json.loads((r / 'stage1_summary.json').read_text()).get('store') or 'CA_1')
    for i, run in enumerate(runs, 1):
        s = json.loads((run / 'stage1_summary.json').read_text())
        store = s.get('store') or 'CA_1'
        if not s.get('future_covariates'):
            continue
        data = Data.get(store, base)
        m, rows, te = rebuild(run, s, data, base)
        saved = pd.read_csv(run / f"{s['model']}_forecasts.csv", parse_dates=['date'])
        with torch.no_grad():
            p0 = m.predict(te)
        key = ['series_id', 'date']
        chk = saved.merge(p0, on=key, suffixes=('_s', '_r'))
        err = float((chk.point_forecast_s - chk.point_forecast_r).abs().max())
        if len(chk) != len(saved) or err > args.tol:
            log.warning(f'{run}: cannot reproduce saved forecasts (max diff {err:.2e}); skipped')
            continue
        w0 = data.score(s['origin'], p0)
        N, n_win, G = training_design(m, rows)
        free_norm, th_norm = surgery(m, N, G)
        with torch.no_grad():
            p1 = m.predict(te)
        w1 = data.score(s['origin'], p1)
        moved = float((p1.point_forecast - p0.point_forecast).abs().mean())
        row = dict(run=str(run), store=store, model=s['model'], origin=s['origin'],
                   cell=run.parent.name, seed=s['seed'], stride=s['stride'],
                   nullity=len(N), n_windows=n_win, wrmsse=w0, wrmsse_saved=s.get('wrmsse'),
                   reproduce_max_diff=err, wrmsse_surgery=w1, free_norm=free_norm,
                   theta_norm=th_norm, mean_abs_forecast_change=moved)
        pd.DataFrame([row]).to_csv(out, mode='a', header=not out.exists(), index=False)
        log.info(f'[{i}/{len(runs)}] {store} {s["model"]} {s["origin"]} {run.parent.name} '
                 f'seed {s["seed"]}: nullity {len(N)}  WRMSSE {w0:.4f} -> {w1:.4f}  '
                 f'|free| {free_norm:.3f}')


if __name__ == '__main__':
    main()
