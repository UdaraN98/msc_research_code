"""
Post-hoc vs trainable hierarchical reconciliation, on a phase-corrected backbone.

Runs on cached Stage-1 weights using phase-aligned inference (PHASE0_FINDINGS.md),
so it needs no retraining.  The phase trim costs `slot_offset` horizon days, so
every arm is scored on the same truncated window.

Two arms:
  post-hoc   independent base forecasts for all n_all nodes (genuinely
             incoherent), projected onto the coherent subspace by
             BU / OLS / WLS-struct / WLS-var / MinT-shrink.
  trainable  the existing Stage-2 differentiable reconciliation losses,
             re-predicted with the same phase alignment so the comparison is
             like-for-like.

Usage:
  uv run python scripts/run_reconciliation_study.py --seed 42
  uv run python scripts/run_reconciliation_study.py --seed 42 --skip-trainable
"""
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.models.all_level_forecast import build_all_level_history, batch_forecast
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mamba_recon import MambaDiffReconModel
from m5_baselines.models.posthoc_reconciliation import reconcile
from m5_baselines.models.ssm_base import SEQ_LEN, set_seed
from run_mamba_ablation import (_load_weights, _copy_model_state, _to_series_df,
                                _deep_merge)

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)

POSTHOC = ('bu', 'ols', 'wls_struct', 'wls_var', 'mint_shrink')
TRAINABLE = ('projection_ols', 'wrmsse', 'levelwise', 'diff_mint_log',
             'erm', 'levelwise_wls', 'sharq_inspired')


def _aligned_forecast(model, H, stride, horizon, fut_dates=None):
    """Base forecasts for every node, with the training phase restored.

    Returns (Y, slot_offset) where Y has `horizon - slot_offset` columns, the
    first aligning to the first forecast day.
    """
    T = H.shape[1]
    off = (T - SEQ_LEN) % stride
    Ht = H[:, :T - off] if off else H
    ctx = Ht[:, -SEQ_LEN:]
    if ctx.shape[1] < SEQ_LEN:
        ctx = np.concatenate(
            [np.zeros((ctx.shape[0], SEQ_LEN - ctx.shape[1]), np.float32), ctx], axis=1)
    scales = np.maximum(Ht.max(axis=1), 1.0).astype(np.float32)
    fcov = None
    if getattr(model, 'future_cov_enabled', False) and model.future_cov_ is not None:
        fcov = (model.future_cov_.rows_for(np.asarray(fut_dates))
                if fut_dates is not None else None)
    Y = batch_forecast(model, ctx, scales, future_cov=fcov)
    return Y[:, off:], off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--base-config', default='configs/default.yaml',
                    help='experiment configs are overrides and lack data/model '
                         'sections; they are deep-merged onto this base')
    ap.add_argument('--artifacts-dir', default='artifacts')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--device', default='mps')
    ap.add_argument('--skip-trainable', action='store_true')
    ap.add_argument('--recon-epochs', type=int, default=10)
    ap.add_argument('--trainable-methods', default=None,
                    help='comma-separated subset of the Stage-2 losses')
    args = ap.parse_args()

    config = yaml.safe_load(open(args.base_config))
    if args.config != args.base_config:
        config = _deep_merge(config, yaml.safe_load(open(args.config)))
    set_seed(args.seed)
    art = Path(args.artifacts_dir) / f'seed_{args.seed}'
    art.mkdir(parents=True, exist_ok=True)
    proc = Path(config['data']['processed_dir'])
    horizon = int(config['forecast']['horizon'])

    S = sparse.load_npz(proc / 'S_matrix.npz')
    order = json.load(open(proc / 'series_ordering.json'))
    lv = json.load(open(proc / 'hierarchy_levels.json'))
    pos = {s: i for i, s in enumerate(order['all'])}
    bottom_rows = np.array([pos[b] for b in order['bottom']])

    log.info('Loading features …')
    f = pd.read_parquet(proc / 'features.parquet')
    f['date'] = pd.to_datetime(f['date'])
    mx = int(f['d_int'].max())
    td = list(range(mx - horizon + 1, mx + 1))
    vd = list(range(mx - 2 * horizon + 1, mx - horizon + 1))
    test, val, train = (f[f.d_int.isin(td)], f[f.d_int.isin(vd)],
                        f[~f.d_int.isin(td + vd)])
    trb = train[['id', 'date', 'sales', 'sell_price']]

    wt = Path(args.weights) if args.weights else art / 'mamba_global_weights.pt'
    model = MambaGlobalModel(config)
    _load_weights(model, wt, train, val)
    stride = model.stride

    # _load_weights restores net/scales/history but NOT the covariate table —
    # it is built in fit() and not part of the checkpoint.  Rebuild it from the
    # full feature frame so it spans the forecast horizon as well as history.
    if model.future_cov_enabled:
        from m5_baselines.models.future_covariates import FutureCovariates
        model.future_cov_ = FutureCovariates(f)
        log.info(f'Rebuilt future covariates over {len(model.future_cov_)} dates')

    # ── histories ─────────────────────────────────────────────────────────
    hist_tv = pd.concat([train[['id', 'date', 'sales']], val[['id', 'date', 'sales']]])
    H_tv, all_ids, _ = build_all_level_history(hist_tv, S, order)
    H_tr, _, _ = build_all_level_history(train[['id', 'date', 'sales']], S, order)

    test_dates = sorted(test.date.unique())
    val_dates = sorted(val.date.unique())

    # ── base forecasts (independent per node => incoherent) ───────────────
    t0 = time.time()
    Y_test, off = _aligned_forecast(model, H_tv, stride, horizon, test_dates)
    Y_val, off_v = _aligned_forecast(model, H_tr, stride, horizon, val_dates)
    log.info(f'Base forecasts in {time.time()-t0:.1f}s  (slot_offset={off}, '
             f'{Y_test.shape[1]}/{horizon} horizon days usable)')

    n_use = Y_test.shape[1]
    score_dates = test_dates[:n_use]
    tb = test[test.date.isin(score_dates)][['id', 'date', 'sales']]

    # residuals for wls_var / mint_shrink, from the validation window
    A_val, _, _ = build_all_level_history(val[['id', 'date', 'sales']], S, order)
    k = min(A_val.shape[1] - off_v, Y_val.shape[1])
    residuals = (A_val[:, off_v:off_v + k] - Y_val[:, :k]).astype(np.float64)
    log.info(f'Residuals for MinT: {residuals.shape}')

    inc = float(np.abs(Y_test - S @ Y_test[bottom_rows]).max())
    log.info(f'Base-forecast incoherence: {inc:.1f}  '
             '(0 would mean reconciliation is a no-op)')

    def _score(bottom_mat, name):
        rows = []
        for i, sid in enumerate(order['bottom']):
            for h, d in enumerate(score_dates):
                rows.append((sid, d, float(bottom_mat[i, h])))
        pr = pd.DataFrame(rows, columns=['series_id', 'date', 'point_forecast'])
        r = compute_wrmsse(train_bottom=trb, test_bottom=tb, pred_bottom=pr,
                           S=S, series_order=order, hierarchy_levels=lv)
        return {'model': name, 'arm': 'post-hoc', 'wrmsse': round(r['wrmsse'], 5),
                'mean_rmsse': round(r['mean_rmsse'], 5),
                **{k2: round(v, 5) for k2, v in r['per_level'].items()}}, pr

    results, preds = [], {}
    for method in POSTHOC:
        t0 = time.time()
        kw = {'residuals': residuals} if method in ('wls_var', 'mint_shrink') else {}
        b = reconcile(Y_test, S, method=method, bottom_rows=bottom_rows,
                      backend='torch', device=args.device, **kw)
        row, pr = _score(b, f'posthoc_{method}')
        row['seconds'] = round(time.time() - t0, 2)
        results.append(row); preds[row['model']] = pr
        log.info(f"  {row['model']:24s} WRMSSE={row['wrmsse']:.5f}  ({row['seconds']}s)")

    # ── trainable Stage-2, re-predicted with the same phase alignment ─────
    if not args.skip_trainable:
        ts, vs = _to_series_df(train), _to_series_df(val)
        methods = (args.trainable_methods.split(',') if args.trainable_methods
                   else list(TRAINABLE))
        for method in methods:
            t0 = time.time()
            c2 = yaml.safe_load(open(args.base_config))
            if args.config != args.base_config:
                c2 = _deep_merge(c2, yaml.safe_load(open(args.config)))
            c2['models']['mamba_recon'] = {'enabled': True, 'pre_epochs': 0,
                                           'recon_epochs': args.recon_epochs,
                                           'recon_method': method}
            c2['inference'] = {'phase_aligned': True}
            mr = MambaDiffReconModel(c2)
            _copy_model_state(model, mr)
            mr.fit(ts, val_df=vs, S_matrix=S, series_order=order, hierarchy_levels=lv)
            pr = mr.predict(test)
            pr['date'] = pd.to_datetime(pr['date'])
            pr = pr[pr.date.isin(score_dates)]
            r = compute_wrmsse(train_bottom=trb, test_bottom=tb, pred_bottom=pr,
                               S=S, series_order=order, hierarchy_levels=lv)
            row = {'model': f'trainable_{method}', 'arm': 'trainable',
                   'wrmsse': round(r['wrmsse'], 5),
                   'mean_rmsse': round(r['mean_rmsse'], 5),
                   **{k2: round(v, 5) for k2, v in r['per_level'].items()},
                   'seconds': round(time.time() - t0, 1)}
            results.append(row); preds[row['model']] = pr
            log.info(f"  {row['model']:24s} WRMSSE={row['wrmsse']:.5f}  ({row['seconds']}s)")

    # Persist per-method forecasts: without them no significance test can be
    # run after the fact, and a 0.8% gap between methods is meaningless until
    # one has been.
    fc_dir = art / 'forecasts'
    fc_dir.mkdir(parents=True, exist_ok=True)
    for name, pr in preds.items():
        pr.to_csv(fc_dir / f'{name}_forecasts.csv', index=False)
    log.info(f'Wrote {len(preds)} per-method forecast files -> {fc_dir}')

    df = pd.DataFrame(results).sort_values('wrmsse')
    out = art / 'reconciliation_study.csv'
    df.to_csv(out, index=False)
    cols = ['model', 'arm', 'wrmsse', 'mean_rmsse', 'Level_1', 'Level_4', 'Level_5', 'Level_10']
    (art / 'reconciliation_study.md').write_text(
        f'# Post-hoc vs trainable reconciliation (seed {args.seed}, '
        f'{n_use}-day window)\n\nBase-forecast incoherence: {inc:.1f}\n\n'
        + df[cols].to_markdown(index=False) + '\n')
    print('\n' + df[cols].to_string(index=False))
    log.info(f'Wrote {out}')


if __name__ == '__main__':
    main()
