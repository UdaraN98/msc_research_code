"""
Mechanism analysis of the covariate–aliasing interaction (paper F4), inference only.

Question: at stride 7 known-future covariates make WRMSSE worse (+17%), at
stride 5 better (−30%).  Is that the covariate PATH acting at inference, or
something the covariates did to the rest of the network during training?

For every completed covariate-on Mamba run (cells s7_cov, s5_cov) under
--stride-root/<origin>/<cell>/seed_<seed>/ this script:

  1. rebuilds the model from the run's config (configs/stride_<cell>.yaml
     merged over configs/default.yaml, as scripts/train_stage1.py does), runs
     fit()'s data preparation WITHOUT training (scales, history, calendar
     table), loads mamba_global_weights.pt, and reproduces the saved
     mamba_global_forecasts.csv on CPU (max |diff| must be < --tol);
  2. (a) re-forecasts with the covariate path switched off at inference, two ways:
         bypass : future_cov=None, the covariate head is skipped entirely
                  (the network's pure positional forecast);
         zeroed : the covariate block set to zeros (the head still adds its
                  context-only term W_ctx·h + b, constant across slots);
     and scores each with compute_wrmsse (origin's train split, as
     train_stage1.py), Level-1 RMSSE and the phase fingerprint, against the
     covariates-on forecast and the matching _nocov run;
  3. (b) store-total error per horizon step and per weekday, and the covariate
     head's contribution per output slot (forecast with covariates − bypass),
     per weekday;
  4. (c) the same per-slot / per-weekday error profile for the matching _nocov
     runs, from their saved forecasts (no covariate part).

Hypothesis under test: at stride 7 the covariate path HURTS at inference
(bypassing it moves WRMSSE back towards s7_nocov); at stride 5 bypassing it
hurts.

Read-only on --stride-root.  Forces CPU ($M5_DEVICE=cpu) unless --device.

Usage
-----
  .venv/bin/python scripts/analyse_covariate_mechanism.py \
      --stride-root /path/to/main/artifacts/stride --out-dir artifacts/mechanism

Outputs (--out-dir): covariate_mechanism.md (tracked), summary.csv,
per_slot.csv, per_weekday.csv (git-ignored).
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
ap.add_argument('--stride-root', required=True,
                help='artifacts/stride of the tree that holds the runs (read only)')
ap.add_argument('--out-dir', default='artifacts/mechanism')
ap.add_argument('--cells', nargs='+', default=['s7_cov', 's5_cov'])
ap.add_argument('--origins', nargs='+', default=['O1', 'O2'])
ap.add_argument('--seeds', nargs='+', type=int, default=None, help='default: all found')
ap.add_argument('--base-config', default='configs/default.yaml')
ap.add_argument('--device', default='cpu')
ap.add_argument('--tol', type=float, default=1e-3,
                help='max |forecast diff| allowed when reproducing the saved CSV')
ap.add_argument('--batch-size', type=int, default=512)
ap.add_argument('--max-runs', type=int, default=0, help='0 = all completed runs')
args = ap.parse_args()

# Before torch / the models are imported: SSMGlobalBase reads it in __init__.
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

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger('mechanism')
for noisy in ('m5_baselines', 'run_mamba_ablation'):
    logging.getLogger(noisy).setLevel(logging.WARNING)

P = 7
WD = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
MODEL = 'mamba_global'


# ── data ─────────────────────────────────────────────────────────────────────

class Data:
    """features.parquet, the hierarchy, and per-origin splits (cached)."""

    def __init__(self, config):
        proc = ROOT / config['data']['processed_dir']
        log.info('Loading features …')
        self.f = pd.read_parquet(proc / 'features.parquet')
        self.f['date'] = pd.to_datetime(self.f['date'])
        self.horizon = int(config['forecast']['horizon'])
        self.S = sparse.load_npz(proc / 'S_matrix.npz')
        self.order = json.load(open(proc / 'series_ordering.json'))
        self.levels = json.load(open(proc / 'hierarchy_levels.json'))
        self._splits = {}

    def split(self, origin):
        if origin not in self._splits:
            tr, va, te, days = rolling_origin_split(self.f, self.horizon, origin)
            self._splits[origin] = (tr, va, te, days,
                                    tr[['id', 'date', 'sales', 'sell_price']].copy())
        return self._splits[origin]

    def score(self, origin, preds):
        tr, va, te, days, train_bottom = self.split(origin)
        preds = preds.copy()
        preds['date'] = pd.to_datetime(preds['date'])   # CSVs hold strings
        r = compute_wrmsse(train_bottom, te[['id', 'date', 'sales']], preds,
                           self.S, self.order, self.levels)
        return r['wrmsse'], r['per_level']['Level_1']


# ── model rebuild + reproduction ─────────────────────────────────────────────

def rebuild(run_dir: Path, summary: dict, data: Data, base_config: dict):
    """The trained model, ready for inference, without retraining."""
    cfg_path = ROOT / summary['config']
    config = _deep_merge(base_config, yaml.safe_load(open(cfg_path)))
    if summary.get('epochs'):
        config.setdefault('models', {}).setdefault(MODEL, {})['epochs'] = summary['epochs']
    m = MambaGlobalModel(config)
    assert m.device.type == args.device, m.device
    if m.stride != summary['stride'] or m.future_cov_enabled != summary['future_covariates']:
        raise ValueError(f'{run_dir}: config does not match the run summary')
    if m.conditioning_enabled:
        raise NotImplementedError('conditioning is not used by the stride study')

    # fit() minus the network: scales_, history_, the calendar table.  The
    # window/val builders and the loop are stubbed (instance attributes), so
    # nothing is trained and no RNG is consumed.
    m._build_train_tensors = lambda rows: (None, None, None, None)
    m._build_val_tensors = lambda combined, val_df: (None, None)
    m._train_loop = lambda *a, **k: None
    tr, va, te, days, _ = data.split(summary['origin'])
    m.fit(tr, val_df=va)

    state = torch.load(run_dir / f'{MODEL}_weights.pt', map_location='cpu',
                       weights_only=False)
    for k in ('input_mode', 'feature_cols', 'feat_mean_', 'feat_std_',
              'loss_type', 'tweedie_p'):
        if k in state:
            setattr(m, k, state[k])
    assert m.input_mode == 'raw'
    saved, rebuilt = state['scales_'], m.scales_
    if set(saved) != set(rebuilt) or any(abs(saved[k] - rebuilt[k]) > 1e-9 for k in saved):
        raise ValueError(f'{run_dir}: per-series scales differ from the saved ones')
    m.scales_ = saved
    m.net = m._build_network().to(m.device)
    m.net.load_state_dict(state['state_dict'])
    m.net.eval()
    return m


def inference_inputs(m, test_df):
    """Contexts and calendar blocks exactly as SSMGlobalBase.predict() builds
    them (raw mode, phase_aligned off), batched over series."""
    test_df = test_df.copy()
    test_df['date'] = pd.to_datetime(test_df['date'])
    fcov = m.future_cov_.extend(test_df)
    hist = m.history_.sort_values(['id', 'date'])
    by_id = {k: g for k, g in hist.groupby('id', sort=False)}
    uids = list(test_df['id'].unique())
    H = m.horizon
    X = np.zeros((len(uids), SEQ_LEN, 1), np.float32)
    FC = np.zeros((len(uids), H, m.future_cov_dim), np.float32)
    scales = np.zeros(len(uids), np.float32)
    # Series with no history rows (first sold in the test window): predict()
    # gives them an all-zero context and NO covariates, whatever the config.
    no_hist = np.zeros(len(uids), bool)
    test_dates = {}
    for n, uid in enumerate(uids):
        scales[n] = m.scales_.get(uid, 1.0)
        g = by_id.get(uid)
        if g is None or g.empty:
            no_hist[n] = True
            continue
        h = g['sales'].to_numpy(np.float32)
        last = pd.Timestamp(g['date'].to_numpy()[-1])
        if len(h) < SEQ_LEN:
            h = np.concatenate([np.zeros(SEQ_LEN - len(h), np.float32), h])
        X[n, :, 0] = h[-SEQ_LEN:] / scales[n]
        fut = pd.date_range(last + m.future_cov_cls.step, periods=H, freq=m.future_cov_cls.freq)
        FC[n] = fcov.rows_for(fut.values)
    for uid, g in test_df.groupby('id', sort=False):
        test_dates[uid] = sorted(g['date'].unique())
    return uids, X, FC, scales, test_dates, no_hist


def forward_variants(m, X, FC, no_hist):
    """Scaled network outputs (N, H) for: with covariates, bypass, zeroed block,
    and the covariate head's own output (with covariates)."""
    net = m.net
    captured = []
    hook = net.future_head.register_forward_hook(
        lambda mod, inp, out: captured.append(out.squeeze(-1).detach()))
    out = {'with': [], 'bypass': [], 'zeroed': [], 'flat': []}
    head = []
    bs = args.batch_size
    try:
        with torch.no_grad():
            for a in range(0, len(X), bs):
                x = torch.from_numpy(X[a:a + bs])
                fc = torch.from_numpy(FC[a:a + bs])
                captured.clear()
                out['with'].append(net(x, future_cov=fc))
                head.append(captured[-1])
                out['bypass'].append(net(x))
                out['zeroed'].append(net(x, future_cov=torch.zeros_like(fc)))
                out['flat'].append(net(x, future_cov=fc.mean(dim=1, keepdim=True)
                                       .expand_as(fc).contiguous()))
    finally:
        hook.remove()
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    res['head'] = torch.cat(head).numpy()
    # predict() runs these without covariates: every variant is the bypass one
    for k in ('with', 'zeroed', 'flat'):
        res[k][no_hist] = res['bypass'][no_hist]
    res['head'][no_hist] = 0.0
    return res


def to_forecast(m, z, scales):
    """Same arithmetic as predict(): float32 output × series scale, clipped."""
    if m.loss_type == 'tweedie':
        return np.exp(np.clip(z, -30.0, 15.0)) * scales[:, None]
    return np.clip(z * scales[:, None], 0.0, None)


def to_frame(uids, F, test_dates, H):
    rows_id, rows_d, rows_f = [], [], []
    for n, uid in enumerate(uids):
        d = test_dates[uid][:H]
        rows_id += [uid] * len(d); rows_d += d; rows_f += list(F[n, :len(d)].astype(float))
    return pd.DataFrame({'series_id': rows_id, 'date': rows_d, 'point_forecast': rows_f})


def max_abs_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    a = a[['series_id', 'date', 'point_forecast']].copy()
    b = b[['series_id', 'date', 'point_forecast']].copy()
    a['date'] = pd.to_datetime(a['date']); b['date'] = pd.to_datetime(b['date'])
    j = a.merge(b, on=['series_id', 'date'], how='outer', suffixes=('_a', '_b'),
                indicator=True)
    if (j['_merge'] != 'both').any():
        raise ValueError(f'forecast rows differ: {(j["_merge"] != "both").sum()} unmatched')
    return float((j['point_forecast_a'] - j['point_forecast_b']).abs().max())


# ── per-slot analysis ────────────────────────────────────────────────────────

def store_totals(preds: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    p = preds.rename(columns={'series_id': 'id'})[['id', 'date', 'point_forecast']].copy()
    p['date'] = pd.to_datetime(p['date'])
    t = test_df[['id', 'date', 'sales']].copy(); t['date'] = pd.to_datetime(t['date'])
    j = p.merge(t, on=['id', 'date'], how='inner')
    return j.groupby('date')[['sales', 'point_forecast']].sum().sort_index()


def slot_table(variants: dict, test_df: pd.DataFrame, extra: dict | None = None) -> pd.DataFrame:
    """One row per output slot: date, weekday, actual store total and, per
    variant, the forecast total and its error (forecast − actual)."""
    out = None
    for name, preds in variants.items():
        tot = store_totals(preds, test_df)
        if out is None:
            out = pd.DataFrame({'date': tot.index, 'actual': tot['sales'].to_numpy()})
            out['slot'] = np.arange(len(out))
            out['weekday'] = [WD[d.dayofweek] for d in out['date']]
        out[f'fc_{name}'] = tot['point_forecast'].to_numpy()
        out[f'err_{name}'] = out[f'fc_{name}'] - out['actual']
    for k, v in (extra or {}).items():
        out[k] = v
    return out


def weekday_table(slots: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in slots.columns if c not in ('date', 'slot', 'weekday')]
    g = slots.groupby('weekday', sort=False)
    wk = g[cols].mean()
    for c in [c for c in slots.columns if c.startswith('err_')]:
        wk[f'abserr_{c[4:]}'] = g[c].apply(lambda s: s.abs().mean())
    return wk.reindex([w for w in WD if w in wk.index])


def fingerprint(slots: pd.DataFrame, name: str) -> dict:
    return phase_fingerprint(slots['actual'].to_numpy(), slots[f'fc_{name}'].to_numpy(), P)


# ── markdown ─────────────────────────────────────────────────────────────────

def md_table(df: pd.DataFrame, floatfmt='.3f', index=True) -> str:
    from tabulate import tabulate
    return tabulate(df, headers='keys', tablefmt='github', floatfmt=floatfmt,
                    showindex=index)


# ── main ─────────────────────────────────────────────────────────────────────

def find_runs(root: Path):
    runs = []
    for cell in args.cells:
        for origin in args.origins:
            for d in sorted((root / origin / cell).glob('seed_*')):
                seed = int(d.name.split('_')[1])
                if args.seeds and seed not in args.seeds:
                    continue
                if (d / 'stage1_summary.json').exists() and (d / f'{MODEL}_weights.pt').exists():
                    runs.append((origin, seed, cell, d))
    runs.sort(key=lambda r: (r[0], r[1], r[2]))
    return runs[:args.max_runs] if args.max_runs else runs


def main():
    root = Path(args.stride_root).resolve()
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_config = yaml.safe_load(open(ROOT / args.base_config))
    data = Data(base_config)
    H = data.horizon

    runs = find_runs(root)
    log.info(f'{len(runs)} completed covariate runs under {root}')
    summary_rows, slot_rows, wk_rows, sections = [], [], [], []
    t_all = time.time()
    for origin, seed, cell, run_dir in runs:
        t0 = time.time()
        summ = json.load(open(run_dir / 'stage1_summary.json'))
        assert summ['origin'] == origin and summ['seed'] == seed and summ['future_covariates']
        tr, va, te, days, _ = data.split(origin)

        m = rebuild(run_dir, summ, data, base_config)
        uids, X, FC, scales, test_dates, no_hist = inference_inputs(m, te)
        z = forward_variants(m, X, FC, no_hist)
        preds = {k: to_frame(uids, to_forecast(m, z[k], scales), test_dates, H)
                 for k in ('with', 'bypass', 'zeroed', 'flat')}

        saved = pd.read_csv(run_dir / f'{MODEL}_forecasts.csv')
        diff = max_abs_diff(preds['with'], saved)
        if not diff < args.tol:
            raise RuntimeError(f'{run_dir}: reproduction failed, max |diff| = {diff:.3g}')
        # every metric below is taken on the reproduced forecast; the saved
        # one is used only as the check above
        scores = {k: data.score(origin, p) for k, p in preds.items()}
        if abs(scores['with'][0] - summ['wrmsse']) > 1e-3:
            raise RuntimeError(f'{run_dir}: WRMSSE {scores["with"][0]:.5f} != '
                               f'summary {summ["wrmsse"]:.5f}')

        # matching no-covariate run (same origin, seed, stride)
        nc_cell = cell.replace('_cov', '_nocov')
        nc_dir = root / origin / nc_cell / f'seed_{seed}'
        nc = None
        if (nc_dir / 'stage1_summary.json').exists():
            nc_pred = pd.read_csv(nc_dir / f'{MODEL}_forecasts.csv')
            nc = {'pred': nc_pred, 'score': data.score(origin, nc_pred)}
            want = json.load(open(nc_dir / 'stage1_summary.json'))['wrmsse']
            if abs(nc['score'][0] - want) > 1e-3:
                raise RuntimeError(f'{nc_dir}: WRMSSE {nc["score"][0]:.5f} != summary {want:.5f}')

        # (b) per output slot: head contribution in sales units (unclipped,
        # summed over series) and the clipped forecast difference
        contrib_sales = (z['head'] * scales[:, None])            # (N, H)
        extra = {'head_contrib_total': contrib_sales.sum(0),
                 'head_contrib_mean_abs': np.abs(contrib_sales).mean(0)}
        variants = {'with': preds['with'], 'bypass': preds['bypass'],
                    'zeroed': preds['zeroed'], 'flat': preds['flat']}
        if nc is not None:
            variants['nocov'] = nc['pred']
        slots = slot_table(variants, te, extra)
        slots['fc_diff_with_minus_bypass'] = slots['fc_with'] - slots['fc_bypass']
        slots['fc_diff_with_minus_flat'] = slots['fc_with'] - slots['fc_flat']
        wk = weekday_table(slots)
        fps = {k: fingerprint(slots, k) for k in variants}
        # Does the covariate path push the forecast the way the bypass
        # forecast is wrong?  corr > 0: it corrects; corr < 0: it adds error.
        need = slots['actual'] - slots['fc_bypass']
        corr_corr = float(np.corrcoef(slots['fc_diff_with_minus_bypass'], need)[0, 1])
        # the same for the calendar-varying part alone (with − flat)
        need_flat = slots['actual'] - slots['fc_flat']
        corr_cal = float(np.corrcoef(slots['fc_diff_with_minus_flat'], need_flat)[0, 1])

        row = {'origin': origin, 'seed': seed, 'cell': cell, 'stride': summ['stride'],
               'repro_max_abs_diff': diff, 'n_series': len(uids),
               'n_no_history': int(no_hist.sum()),
               'wrmsse_with': scores['with'][0], 'wrmsse_bypass': scores['bypass'][0],
               'wrmsse_zeroed': scores['zeroed'][0], 'wrmsse_flat': scores['flat'][0],
               'wrmsse_nocov': nc['score'][0] if nc else np.nan,
               'l1_with': scores['with'][1], 'l1_bypass': scores['bypass'][1],
               'l1_zeroed': scores['zeroed'][1], 'l1_flat': scores['flat'][1],
               'l1_nocov': nc['score'][1] if nc else np.nan,
               'shift_with': fps['with']['best_shift'], 'shift_bypass': fps['bypass']['best_shift'],
               'shift_zeroed': fps['zeroed']['best_shift'], 'shift_flat': fps['flat']['best_shift'],
               'shift_nocov': fps['nocov']['best_shift'] if nc else np.nan,
               'corr0_with': fps['with']['corr_shift0'], 'corr0_bypass': fps['bypass']['corr_shift0'],
               'corr0_nocov': fps['nocov']['corr_shift0'] if nc else np.nan,
               'contrib_vs_needed_corr': corr_corr, 'calendar_vs_needed_corr': corr_cal,
               'calendar_wk_range': float(wk['fc_diff_with_minus_flat'].max()
                                          - wk['fc_diff_with_minus_flat'].min()),
               'contrib_wk_range': float(wk['fc_diff_with_minus_bypass'].max()
                                         - wk['fc_diff_with_minus_bypass'].min()),
               'contrib_mean': float(slots['fc_diff_with_minus_bypass'].mean()),
               'seconds': round(time.time() - t0, 1)}
        row['d_bypass_vs_with'] = row['wrmsse_bypass'] - row['wrmsse_with']
        row['d_zeroed_vs_with'] = row['wrmsse_zeroed'] - row['wrmsse_with']
        row['d_flat_vs_with'] = row['wrmsse_flat'] - row['wrmsse_with']
        row['d_zeroed_vs_nocov'] = row['wrmsse_zeroed'] - row['wrmsse_nocov']
        row['d_flat_vs_nocov'] = row['wrmsse_flat'] - row['wrmsse_nocov']
        row['d_bypass_vs_nocov'] = row['wrmsse_bypass'] - row['wrmsse_nocov']
        row['d_with_vs_nocov'] = row['wrmsse_with'] - row['wrmsse_nocov']
        summary_rows.append(row)
        for df, store in ((slots, slot_rows), (wk.reset_index(), wk_rows)):
            d = df.copy(); d.insert(0, 'cell', cell); d.insert(0, 'seed', seed)
            d.insert(0, 'origin', origin); store.append(d)
        sections.append((origin, seed, cell, row, slots, wk, nc is not None))
        log.info(f'{origin} seed {seed} {cell}: repro {diff:.2e} | WRMSSE with '
                 f'{row["wrmsse_with"]:.4f} bypass {row["wrmsse_bypass"]:.4f} zeroed '
                 f'{row["wrmsse_zeroed"]:.4f} flat {row["wrmsse_flat"]:.4f} nocov {row["wrmsse_nocov"]:.4f} | shift '
                 f'{row["shift_with"]}/{row["shift_bypass"]}/{row["shift_nocov"]} '
                 f'({row["seconds"]:.0f}s)')

    if not summary_rows:
        raise SystemExit('no completed covariate runs found')

    # (c) every completed _nocov run: its own positional profile, from the
    # saved forecast (these models have no covariate path)
    nocov_rows, nocov_sections = [], []
    for cell in [c.replace('_cov', '_nocov') for c in args.cells]:
        for origin in args.origins:
            for d in sorted((root / origin / cell).glob('seed_*')):
                seed = int(d.name.split('_')[1])
                if args.seeds and seed not in args.seeds:
                    continue
                if not (d / 'stage1_summary.json').exists():
                    continue
                te = data.split(origin)[2]
                pred = pd.read_csv(d / f'{MODEL}_forecasts.csv')
                w, l1 = data.score(origin, pred)
                slots = slot_table({'nocov': pred}, te)
                wk = weekday_table(slots)
                fp = fingerprint(slots, 'nocov')
                r = {'origin': origin, 'seed': seed, 'cell': cell, 'wrmsse': w, 'l1': l1,
                     'best_shift': fp['best_shift'], 'corr_shift0': fp['corr_shift0'],
                     'corr_best': fp['corr_best']}
                nocov_rows.append(r)
                nocov_sections.append((origin, seed, cell, r, slots, wk))
                for df, store in ((slots, slot_rows), (wk.reset_index(), wk_rows)):
                    x = df.copy(); x.insert(0, 'cell', cell); x.insert(0, 'seed', seed)
                    x.insert(0, 'origin', origin); store.append(x)
    nocov = pd.DataFrame(nocov_rows)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / 'summary.csv', index=False)
    pd.concat(slot_rows).to_csv(out_dir / 'per_slot.csv', index=False)
    pd.concat(wk_rows).to_csv(out_dir / 'per_weekday.csv', index=False)
    write_report(out_dir / 'covariate_mechanism.md', summary, sections, nocov,
                 nocov_sections, root, time.time() - t_all)
    log.info(f'Report → {out_dir / "covariate_mechanism.md"}')


def write_report(path, summary, sections, nocov, nocov_sections, root, seconds):
    V = ('bypass', 'zeroed', 'flat')
    L = []
    L.append('# Covariate mechanism: switching the covariate path off at inference\n')
    L.append(f'Generated by `scripts/analyse_covariate_mechanism.py` from the completed '
             f'Mamba stride-study runs in the main tree\'s `artifacts/{root.name}/` (read '
             f'only): {len(summary)} covariate-on runs, inference on CPU, '
             f'{seconds / 60:.1f} min in total.  Each run\'s saved forecast was first '
             f'reproduced from its weights (max |diff| ≤ '
             f'{summary["repro_max_abs_diff"].max():.1e}, tolerance {args.tol:g}), and its '
             f'WRMSSE matched the run summary to within 1e-3.  The same held for each '
             f'`_nocov` run\'s saved forecast.  Re-run the script to regenerate this file '
             f'as more seeds finish.\n')
    L.append('Variants of each covariate-on model, all from the same weights:\n')
    L.append('- **with**: covariates on (the run\'s own forecast).')
    L.append('- **bypass**: covariate head skipped (`future_cov=None`).  This removes the '
             'head\'s weekday pattern *and* its context-only level term, leaving the '
             'base head alone.')
    L.append('- **zeroed**: covariate block set to zeros.  The head still adds its '
             'context-only term `W_ctx·h + b`, which is the same for every slot.')
    L.append('- **flat**: each series\' covariate rows replaced by their mean over the '
             'horizon.  The head is linear, so this keeps its average contribution and '
             'removes exactly the part that varies by slot (the calendar signal).')
    L.append('- **nocov**: the matching `_nocov` run (same origin, seed and stride), '
             'a separately trained model.\n')
    L.append('Metrics: WRMSSE on CA_1 at the run\'s origin, with scales and weights from '
             'the origin\'s train split, as in `train_stage1.py`.  L1 is the Level-1 '
             '(store-total) RMSSE.  Shift is the `phase_fingerprint` best shift of the '
             'store total (0 = in phase).\n')

    L.append('## Hypothesis\n')
    L.append('At stride 7 the covariate path hurts at inference: switching it off lowers '
             'WRMSSE, towards s7_nocov.  At stride 5, switching it off hurts.\n')
    t = []
    for cell in summary['cell'].unique():
        s = summary[summary['cell'] == cell]
        for v in V:
            d = s[f'd_{v}_vs_with']
            t.append({'cell': cell, 'variant': v, 'runs': len(s),
                      'mean Δ(variant − with)': d.mean(), 'min': d.min(), 'max': d.max(),
                      'variant better': f'{int((d < 0).sum())}/{len(s)}',
                      'mean W variant': s[f'wrmsse_{v}'].mean(),
                      'mean W with': s['wrmsse_with'].mean(),
                      'mean W nocov': s['wrmsse_nocov'].mean()})
    L.append(md_table(pd.DataFrame(t), index=False))
    L.append('')
    for cell, want in (('s7_cov', 'better'), ('s5_cov', 'worse')):
        s = summary[summary['cell'] == cell]
        if s.empty:
            continue
        parts = []
        for v in V:
            d = s[f'd_{v}_vs_with']
            ok = (d < 0) if want == 'better' else (d > 0)
            verdict = ('holds' if ok.all() else 'fails' if not ok.any() else 'mixed')
            parts.append(f'{v}: {verdict} ({int(ok.sum())}/{len(s)})')
        L.append(f'- **{cell}**, expected "switching off makes WRMSSE {want}": '
                 + '; '.join(parts) + '.')
    L.append('')

    L.append('## Summary per run\n')
    cols = ['origin', 'seed', 'cell', 'wrmsse_with', 'wrmsse_bypass', 'wrmsse_zeroed',
            'wrmsse_flat', 'wrmsse_nocov', 'l1_with', 'l1_bypass', 'l1_zeroed', 'l1_flat',
            'l1_nocov', 'shift_with', 'shift_bypass', 'shift_zeroed', 'shift_flat',
            'shift_nocov']
    t = summary[cols].copy()
    for c in [c for c in cols if c.startswith('shift_')]:
        t[c] = t[c].map(lambda v: '' if pd.isna(v) else f'{int(v):+d}')
    t.columns = ['origin', 'seed', 'cell', 'W with', 'W bypass', 'W zeroed', 'W flat',
                 'W nocov', 'L1 with', 'L1 bypass', 'L1 zeroed', 'L1 flat', 'L1 nocov',
                 'sh with', 'sh byp', 'sh zero', 'sh flat', 'sh nocov']
    L.append(md_table(t, index=False))
    L.append('')
    L.append('Changes in WRMSSE (variant − with, and variant − nocov):\n')
    t = summary[['origin', 'seed', 'cell', 'd_bypass_vs_with', 'd_zeroed_vs_with',
                 'd_flat_vs_with', 'd_with_vs_nocov', 'd_bypass_vs_nocov',
                 'd_zeroed_vs_nocov', 'd_flat_vs_nocov']].copy()
    t.columns = ['origin', 'seed', 'cell', 'byp−with', 'zero−with', 'flat−with',
                 'with−nocov', 'byp−nocov', 'zero−nocov', 'flat−nocov']
    L.append(md_table(t, floatfmt='+.3f', index=False))
    L.append('')
    L.append('What the covariate path does to the store-total forecast:\n')
    t = summary[['origin', 'seed', 'cell', 'contrib_mean', 'contrib_wk_range',
                 'contrib_vs_needed_corr', 'calendar_wk_range', 'calendar_vs_needed_corr',
                 'corr0_with', 'corr0_bypass', 'corr0_nocov']].copy()
    t.columns = ['origin', 'seed', 'cell', 'with−byp: mean/slot', 'with−byp: weekday range',
                 'corr(with−byp, actual−byp)', 'with−flat: weekday range',
                 'corr(with−flat, actual−flat)', 'corr@0 with', 'corr@0 bypass',
                 'corr@0 nocov']
    L.append(md_table(t, floatfmt='.3g', index=False))
    L.append('')
    L.append('*corr(with − X, actual − X)*: the correlation, over the 28 slots, between '
             'what the covariate path adds and what forecast X is missing.  Positive means '
             'the path corrects X; negative means it adds error.  `with − flat` is the '
             'calendar (slot-varying) part alone.\n')

    L.append('## (b) Per run: weekday profile of the store total\n')
    L.append('Each value is the mean over the four slots of that weekday:\n')
    L.append('- `fc_*`: forecast totals;')
    L.append('- `abserr_*`: mean |forecast − actual|;')
    L.append('- `with−byp` and `with−flat`: the covariate path\'s effect on the store '
             'forecast (all of it, and its calendar part);')
    L.append('- `head Σ`: the head\'s own output in sales units, unclipped and summed over '
             'series;')
    L.append('- `head mean|.|`: the head\'s mean absolute output per series.\n')
    L.append('Per-horizon-step rows are in `per_slot.csv`, per-weekday rows in '
             '`per_weekday.csv`.\n')
    ren = {'fc_diff_with_minus_bypass': 'with−byp', 'fc_diff_with_minus_flat': 'with−flat',
           'head_contrib_total': 'head Σ', 'head_contrib_mean_abs': 'head mean|.|'}
    for origin, seed, cell, row, slots, wk, has_nc in sections:
        L.append(f'### {origin} · seed {seed} · {cell}\n')
        L.append(f'WRMSSE with {row["wrmsse_with"]:.4f}, bypass {row["wrmsse_bypass"]:.4f}, '
                 f'zeroed {row["wrmsse_zeroed"]:.4f}, flat {row["wrmsse_flat"]:.4f}'
                 + (f', nocov {row["wrmsse_nocov"]:.4f}' if has_nc else '')
                 + f'.  Shift: with {row["shift_with"]:+d}, bypass {row["shift_bypass"]:+d}, '
                 f'flat {row["shift_flat"]:+d}'
                 + (f', nocov {int(row["shift_nocov"]):+d}' if has_nc else '') + '.\n')
        keep = (['actual', 'fc_with', 'fc_bypass', 'fc_flat'] + (['fc_nocov'] if has_nc else [])
                + list(ren) + ['abserr_with', 'abserr_bypass', 'abserr_flat']
                + (['abserr_nocov'] if has_nc else []))
        L.append(md_table(wk[keep].rename(columns=ren), floatfmt='.1f'))
        L.append('')
        s = slots.copy()
        s['week'] = s['slot'] // 7 + 1
        e = s.groupby('week')[[c for c in s.columns if c.startswith('err_')]] \
            .apply(lambda d: d.abs().mean())
        e.columns = [f'MAE {c[4:]}' for c in e.columns]
        L.append('Store-total |error| per horizon week (slots 1–7, 8–14, …):\n')
        L.append(md_table(e, floatfmt='.1f'))
        L.append('')

    if len(nocov):
        L.append('## (c) No-covariate runs: the positional profile\n')
        L.append('Every completed `_nocov` run of the same cells, from its saved '
                 'forecast.  These models have no covariate path.\n')
        L.append(md_table(nocov[['origin', 'seed', 'cell', 'wrmsse', 'l1', 'best_shift',
                                 'corr_shift0', 'corr_best']], index=False))
        L.append('')
        for origin, seed, cell, r, slots, wk in nocov_sections:
            L.append(f'### {origin} · seed {seed} · {cell}\n')
            L.append(f'WRMSSE {r["wrmsse"]:.4f}, L1 {r["l1"]:.3f}, shift '
                     f'{r["best_shift"]:+d}.\n')
            L.append(md_table(wk[['actual', 'fc_nocov', 'err_nocov', 'abserr_nocov']],
                              floatfmt='.1f'))
            L.append('')
            s = slots.copy(); s['week'] = s['slot'] // 7 + 1
            e = s.groupby('week')['err_nocov'].apply(lambda d: d.abs().mean()).to_frame('MAE nocov')
            L.append('Store-total |error| per horizon week:\n')
            L.append(md_table(e, floatfmt='.1f'))
            L.append('')

    path.write_text('\n'.join(L))


if __name__ == '__main__':
    main()
