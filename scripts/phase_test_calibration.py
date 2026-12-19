"""
Size and power of the stride-aliasing detection test (m5_baselines.phase_lock).

Two levels are calibrated:

  L1  phase_stratified_test     within ONE model: does the loss depend on the
                                issue phase?  Permutation of residue labels
                                within cycles (rotation or shuffle).
  L2  control_calibrated_test   is the model MORE phase-dependent than
                                coprime-stride controls of the same family
                                on the same data?  (rank of the model's L1
                                effect size among the controls')

Generator: scripts/synthetic_phase_lock.py (Poisson series sharing one
calendar-anchored seasonal profile of period P; direct multi-step MLP on
windows cut at stride s; the same number of gradient steps for every stride).
Each replicate draws a fresh panel; every model gets a fresh initialisation.

Per (P, replicate): one suspect model per g (g = 1 is the SIZE case; strides
cycled over replicates) and M coprime-stride controls (strides cycled, fresh
inits).  Forecasts are issued from K whole cycles of consecutive issue times
right after the training data and scored against the REALISED Poisson draws,
so consecutive losses are correlated as in a real rolling evaluation.  Loss
per issue time = mean over series of RMSE / series level, over

  full  : all H steps (H is a multiple of P: no intrinsic phase dependence)
  short : the first ceil(P/2) steps only: whether the seasonal peak is scored
          depends on the issue phase (intrinsic phase difficulty).

L1 adjustments: raw; sib = minus the loss of control #0 (a coprime sibling,
adjust='diff'); snaive = log ratio to seasonal naive (adjust='log_ratio').
The contrast statistic at g = 1 uses the pseudo-trained residue {L mod P}
(what stride P would train on), which measures its size.

Usage
  M5_DEVICE=cpu python scripts/phase_test_calibration.py              # full (~15 min CPU)
  M5_DEVICE=cpu python scripts/phase_test_calibration.py --quick      # smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import gcd
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m5_baselines.phase_lock import phase_stratified_test, trained_phases  # noqa: E402

# period -> (context L, horizon H, issue cycles K)
SHAPES = {7: (56, 28, 4), 12: (48, 24, 3), 24: (96, 48, 2)}
# period -> {g: strides cycled over replicates}; g = 1 also supplies the controls
STRIDES = {
    7:  {1: [1, 2, 3, 4, 5, 6, 8, 9], 7: [7, 14]},
    12: {1: [1, 5, 7, 11, 13], 2: [2, 10], 3: [3, 9], 4: [4, 8], 6: [6, 18], 12: [12, 24]},
    24: {1: [1, 5, 7, 11, 13], 2: [2, 10], 3: [3, 9], 4: [4, 20], 6: [6, 18],
         8: [8, 16], 12: [12, 36], 24: [24, 48]},
}
STATS = {'anova': 'rel_dispersion', 'coset_scan': 'rel_gap', 'contrast': 'rel'}
# L2 relevance margins: ratio (anova, coset_scan) and shift in relative-loss units (contrast)
MARGINS = {'anova': 2.0, 'coset_scan': 2.0, 'contrast': 0.02}


def profile(P: int) -> np.ndarray:
    """Same asymmetric profile as scripts/synthetic_phase_lock.py."""
    ph = np.arange(P)
    p = 1.0 + 0.45 * np.sin(2 * np.pi * ph / P)
    p[-max(1, P // 4):] += 0.6
    return p / p.mean()


def make_panel(P, n_series, t_total, seed):
    rng = np.random.default_rng(seed)
    level = rng.uniform(2.0, 20.0, n_series)
    mean = level[:, None] * profile(P)[np.arange(t_total) % P][None, :]
    return rng.poisson(mean).astype(np.float32)


def _losses(f, y, e_idx, H, h_short, level):
    """Per issue time: mean over series of scaled RMSE, full horizon and short."""
    full, short = [], []
    for k, e in enumerate(e_idx):
        err = (f[k] - y[:, e:e + H]) ** 2                     # (n_series, H)
        full.append(float((np.sqrt(err.mean(1)) / level).mean()))
        short.append(float((np.sqrt(err[:, :h_short].mean(1)) / level).mean()))
    return np.array(full), np.array(short)


def job(spec):
    """Train one model; return its per-issue-time losses (and seasonal naive's)."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    P, s, rep, a = spec['P'], spec['s'], spec['rep'], spec['args']
    L, H, K = SHAPES[P]
    t_train = a['n_cycles'] * P
    e_idx = t_train + np.arange(K * P)                       # issue times (context ends)
    y = make_panel(P, a['n_series'], t_train + K * P + H, seed=10_000 * P + rep)
    level = y[:, :t_train].mean(1).clip(min=1e-3)
    scale = y[:, :t_train].max(1, keepdims=True).clip(min=1.0)
    yn = torch.tensor(y / scale)

    starts = np.arange(0, t_train - L - H + 1, s)
    torch.manual_seed(spec['init'])
    rng = np.random.default_rng(spec['init'] + 1)
    net = nn.Sequential(nn.Linear(L, a['hidden']), nn.ReLU(),
                        nn.Linear(a['hidden'], a['hidden']), nn.ReLU(),
                        nn.Linear(a['hidden'], H))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    offs = torch.arange(L + H)
    for _ in range(a['steps']):
        si = torch.from_numpy(rng.integers(0, a['n_series'], a['batch']))
        wi = torch.from_numpy(starts[rng.integers(0, len(starts), a['batch'])])
        w = yn[si[:, None], wi[:, None] + offs[None, :]]
        loss = ((net(w[:, :L]) - w[:, L:]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        f = np.stack([net(yn[:, e - L:e]).numpy() for e in e_idx]) * scale[None]
    h_short = (P + 1) // 2
    full, short = _losses(f, y, e_idx, H, h_short, level)
    out = {'P': P, 's': s, 'rep': rep, 'g': gcd(s, P), 'role': spec['role'],
           'full': full, 'short': short, 'residues': e_idx % P,
           'trained': trained_phases(s, P, L)}
    if spec.get('snaive'):
        reps = H // P + 1
        fs = np.stack([np.tile(y[:, e - P:e], reps)[:, :H] for e in e_idx])
        out['sn_full'], out['sn_short'] = _losses(fs, y, e_idx, H, h_short, level)
    return out


def specs_for(periods, reps, n_controls, args):
    specs = []
    for P in periods:
        cop = STRIDES[P][1]
        for rep in range(reps):
            for c in range(n_controls):
                specs.append({'P': P, 's': cop[(rep + c + 1) % len(cop)], 'rep': rep,
                              'init': 7_000_000 + 1000 * rep + c, 'args': args,
                              'role': f'control{c}', 'snaive': c == 0})
            for g, strides in STRIDES[P].items():
                specs.append({'P': P, 's': strides[rep % len(strides)], 'rep': rep,
                              'init': 1000 * g + rep, 'args': args, 'role': 'test'})
    return specs


def suspect_set(m):
    P = m['P']
    return m['trained'] if m['g'] > 1 else [SHAPES[P][0] % P]   # pseudo-trained at g = 1


def l1_rows(m, ctrl0, n_perm):
    """Within-model (L1) tests for one suspect model, all variants."""
    P, tr, rows = m['P'], suspect_set(m), []
    for loss in ('full', 'short'):
        for adj in ('raw', 'sib', 'snaive'):
            kw = {}
            if adj == 'sib':
                kw = {'reference': ctrl0[loss], 'adjust': 'diff'}
            elif adj == 'snaive':
                kw = {'reference': ctrl0['sn_' + loss], 'adjust': 'log_ratio'}
            for K in ('all', 1):
                n = len(m[loss]) if K == 'all' else P
                kk = {k: (v[:n] if k == 'reference' else v) for k, v in kw.items()}
                for scheme in ('rotate', 'shuffle'):
                    o = phase_stratified_test(m[loss][:n], m['residues'][:n], P, trained=tr,
                                              n_perm=n_perm, seed=m['rep'], scheme=scheme, **kk)
                    rows.append({
                        'level': 'L1', 'P': P, 'g': m['g'], 's': m['s'], 'rep': m['rep'],
                        'loss': loss, 'adjust': adj, 'K': str(K), 'scheme': scheme,
                        **{st: o[st]['p_value'] for st in STATS},
                        'g_hat': o['coset_scan']['g_hat'],
                        'set_hat_ok': sorted(o['coset_scan']['trained_hat']) == sorted(tr),
                    })
    return rows


def effect(m, loss, K, tr):
    n = len(m[loss]) if K == 'all' else m['P']
    o = phase_stratified_test(m[loss][:n], m['residues'][:n], m['P'], trained=tr,
                              n_perm=1, seed=0)
    return {st: o[st][key] for st, key in STATS.items()}


def l2_rows(m, controls):
    """Control-calibrated (L2) rank tests for one suspect model."""
    tr, rows = suspect_set(m), []
    for loss in ('full', 'short'):
        for K in ('all', 1):
            em = effect(m, loss, K, tr)
            ec = [effect(c, loss, K, tr) for c in controls]
            base = {'level': 'L2', 'P': m['P'], 'g': m['g'], 's': m['s'], 'rep': m['rep'],
                    'loss': loss, 'adjust': 'raw', 'K': str(K)}
            exact = {**base, 'scheme': f'rank{len(controls)}'}
            marg = {**base, 'scheme': f'rank{len(controls)}+margin'}
            for st in STATS:
                cv = np.array([e[st] for e in ec])
                # relevance margin: ratio for the positive black-box effects, shift for contrast
                adj = em[st] / MARGINS[st] if st != 'contrast' else em[st] - MARGINS[st]
                exact[st] = float((1 + np.sum(cv >= em[st] - 1e-12)) / (1 + len(cv)))
                marg[st] = float((1 + np.sum(cv >= adj - 1e-12)) / (1 + len(cv)))
                exact[f'eff_{st}'] = em[st]
                exact[f'ctrl_{st}'] = float(np.median(cv))
            rows += [exact, marg]
    return rows


def regime(g, P):
    return 'g=1 (size)' if g == 1 else ('g=P' if g == P else '1<g<P')


def rates(df, alpha, keys):
    d = df.copy()
    for st in STATS:
        d[st] = d[st] <= alpha
    return (d.groupby(keys, sort=True)
             .agg(reps=('rep', 'size'), anova=('anova', 'mean'),
                  coset_scan=('coset_scan', 'mean'), contrast=('contrast', 'mean'))
             .reset_index())


def fmt(t):
    t = t.copy()
    for st in STATS:
        t[st] = t[st].map(lambda v: f'{v:.3f}')
    return t.to_markdown(index=False)


def wide(df, alpha, sel_cols):
    """P x g table of one statistic's rejection rate per variant."""
    out = []
    for keys, d in df.groupby(sel_cols, sort=False):
        t = rates(d, alpha, ['P', 'g'])
        for _, r in t.iterrows():
            out.append({**dict(zip(sel_cols, keys)), 'P': r.P, 'g': r.g,
                        'anova': r.anova, 'coset_scan': r.coset_scan,
                        'contrast': r.contrast})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--controls', type=int, default=19)
    ap.add_argument('--periods', type=int, nargs='+', default=[7, 12, 24])
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--n-series', type=int, default=100)
    ap.add_argument('--n-cycles', type=int, default=40)
    ap.add_argument('--n-perm', type=int, default=999)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='artifacts/detection')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.quick:
        a.reps, a.steps, a.periods, a.controls = 3, 200, [7], 4
    args = {k: getattr(a, k) for k in ('steps', 'batch', 'hidden', 'n_series', 'n_cycles')}

    specs = specs_for(a.periods, a.reps, a.controls, args)
    t0 = time.time()
    print(f'{len(specs)} models on {a.workers} workers …', flush=True)
    res = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(job, specs, chunksize=4)):
            res.append(r)
            if (i + 1) % 500 == 0:
                print(f'  {i + 1}/{len(specs)} models ({time.time() - t0:.0f}s)', flush=True)
    train_s = time.time() - t0

    ctrls = {}
    for r in res:
        if r['role'] != 'test':
            ctrls.setdefault((r['P'], r['rep']), []).append(r)
    rows = []
    for r in res:
        if r['role'] == 'test':
            cs = ctrls[(r['P'], r['rep'])]
            c0 = next(c for c in cs if c['role'] == 'control0')
            rows += l1_rows(r, c0, a.n_perm)
            rows += l2_rows(r, cs)
    df = pd.DataFrame(rows)
    df['regime'] = [regime(g, P) for g, P in zip(df.g, df.P)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'phase_test_calibration.csv', index=False)
    total_s = time.time() - t0

    acc = []
    for r in res:
        trm = np.isin(r['residues'], r['trained'])
        acc.append({'P': r['P'], 'g': r['g'], 'role': 'control' if r['role'] != 'test' else 'suspect',
                    'loss_trained_phase': r['full'][trm].mean(),
                    'loss_untrained_phase': r['full'][~trm].mean() if (~trm).any() else np.nan})
    acc = (pd.DataFrame(acc).query("role == 'suspect'").drop(columns='role')
           .groupby(['P', 'g']).mean().round(4).reset_index())

    alpha = a.alpha
    se = np.sqrt(alpha * (1 - alpha) / a.reps)
    md = ['# Stride-aliasing detection test: size and power (synthetic)', '',
          f'Generated by `scripts/phase_test_calibration.py` in {total_s / 60:.1f} min '
          f'({train_s / 60:.1f} min training, {len(specs)} models) on CPU, '
          f'{a.workers} workers x 1 thread.  Raw rows: `phase_test_calibration.csv` (not tracked).', '',
          '## Settings', '',
          f'- {a.reps} replicates per (P, g): fresh Poisson panel per replicate, fresh init per model',
          f'- strides cycled within each g: `{json.dumps({P: STRIDES[P] for P in a.periods})}`',
          f'- per (P, replicate): one suspect model per g and {a.controls} coprime-stride controls '
          '(strides cycled from the g = 1 list, independent inits)',
          f'- MLP {a.hidden}-{a.hidden}, {a.steps} Adam steps x batch {a.batch} for every stride, '
          f'{a.n_series} series, {a.n_cycles} training cycles',
          f'- (L, H, K issue cycles) per P: `{ {P: SHAPES[P] for P in a.periods} }`; issue '
          'times are K*P consecutive context ends right after the training data; losses vs the '
          'realised Poisson draws; `full` = whole horizon, `short` = first ceil(P/2) steps',
          f'- L1 n_perm = {a.n_perm}; alpha = {alpha}; Monte Carlo SE of a rejection rate of 0.05 '
          f'at {a.reps} replicates: {se:.3f}',
          '- contrast at g = 1: pseudo-trained residue {L mod P}', '',
          '## Mean full-horizon loss of the suspect models', '',
          acc.to_markdown(index=False), '']

    def section(title, d, keys, note=''):
        md.extend([f'## {title}', '', note, '', fmt(rates(d, alpha, keys)), ''])

    L1, L2 = df[df.level == 'L1'], df[df.level == 'L2']
    l1sel = (L1.K == 'all') & (L1.scheme == 'rotate') & (L1.loss == 'full')
    main1 = L1[l1sel & (L1.adjust == 'raw')]
    exact = f'rank{a.controls}'
    main2 = L2[(L2.K == 'all') & (L2.loss == 'full') & (L2.scheme == exact)]
    marg2 = L2[(L2.K == 'all') & (L2.loss == 'full') & (L2.scheme == exact + '+margin')]
    section('L2 (recommended): control-calibrated, full-horizon loss, K whole cycles',
            main2, ['P', 'regime', 'g'],
            f'Rejection rate at alpha = {alpha}.  g = 1 rows are the SIZE (exact by '
            f'construction: the g = 1 suspect is exchangeable with the controls), the rest '
            f'POWER.  Statistic = L1 effect size: anova -> rel_dispersion, coset_scan -> '
            f'rel_gap (both black box), contrast -> rel (needs the trained set); '
            f'p = rank among {a.controls} controls.')
    section('L2 with a relevance margin (same design)',
            marg2, ['P', 'regime', 'g'],
            f'H0: the suspect is at most {MARGINS["anova"]:g}x (anova, coset_scan) / '
            f'{MARGINS["contrast"]:g} more (contrast, relative-loss units) phase-dependent than '
            'its controls; p = rank of the margin-adjusted suspect effect among the controls.  '
            'Conservative at g = 1 by construction; the question is the power cost.')
    section('L1: within-model permutation, full-horizon loss, raw, K whole cycles, rotation',
            main1, ['P', 'regime', 'g'],
            'g = 1 rows are the SIZE against the null "no phase dependence".')
    section('L1 with a seasonal-naive reference (log ratio), otherwise as above',
            L1[l1sel & (L1.adjust == 'snaive')], ['P', 'regime', 'g'])
    section('Size (g = 1) of every variant',
            df[df.g == 1], ['level', 'P', 'loss', 'adjust', 'K', 'scheme'],
            '`short` = intrinsic phase difficulty.  K = 1: a single cycle of issue times (as on '
            'NN5): rotation cannot go below p = 1/P, and with one issue time per residue the '
            'black-box L1 statistics are permutation-invariant (p = 1).')
    section('Power (g > 1) of every variant, pooled over 1 < g < P and g = P separately',
            df[df.g > 1], ['level', 'P', 'regime', 'loss', 'adjust', 'K', 'scheme'])
    blind = (main1[main1.g > 1].assign(g_ok=lambda d: d.g_hat == d.g)
             .groupby(['P', 'g']).agg(g_hat_correct=('g_ok', 'mean'),
                                     trained_set_correct=('set_hat_ok', 'mean')).reset_index())
    md.extend(['## Blind recovery of the trained set (coset-scan argmax; L1 main variant)', '',
               blind.round(3).to_markdown(index=False), ''])
    eff = (main2.groupby(['P', 'g'])[[f'eff_{s}' for s in STATS] + [f'ctrl_{s}' for s in STATS]]
           .median().round(4).reset_index())
    md.extend(['## Median effect sizes: suspect (eff_) vs median of its controls (ctrl_)', '',
               eff.to_markdown(index=False), ''])
    (out / 'phase_test_calibration.md').write_text('\n'.join(md))
    json.dump(vars(a), open(out / 'phase_test_calibration_args.json', 'w'), indent=2)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
