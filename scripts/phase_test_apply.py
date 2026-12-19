"""
Apply the stride-aliasing detection test to finished stride-study runs (read-only).

Reads  <root>/<model>/<origin>/<cell>/seed_<s>/stage1_summary.json  (NN5:
issue_day_table; electricity: issue_hour_table) and tests, without retraining,
whether each cell's per-issue-time loss depends on the issue phase.  Loss per
issue time = mean RMSSE over series (`mean_rmsse` in the table); residue =
the table's `phase` (issue_end_t mod P); trained set = the table's `trained`
flags.

NN5 runs issue from ONE week (7 issue days, one per weekday), so each run is
a single block with one loss per residue.  Consequences (see
phase_lock.phase_stratified_test):
  * within one run the black-box L1 statistics are permutation-invariant,
    and the known-set contrast cannot go below p = 1/7;
  * pooling runs (blocks = runs) gives L1 resolution 7**n_runs, but the
    trained weekday is the SAME in every run, so L1 then also tests
    "is that weekday intrinsically easier" -- checked on the coprime cells;
  * L2 (control_calibrated_test) compares each suspect cell's per-run effect
    sizes with the coprime cells' (s5, s8) of the same family, covariate
    setting and origin (strata = origin).  This is the test with the right
    null for aliasing.  As a real-data size check s5 is also tested against
    s8.

Usage
  python scripts/phase_test_apply.py --root artifacts/stride/nn5 \
      --out artifacts/detection/phase_test_nn5.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m5_baselines.phase_lock import (control_calibrated_test, control_effect_bound,  # noqa: E402
                                     phase_stratified_test)

STATS = {'anova': 'rel_dispersion', 'coset_scan': 'rel_gap', 'contrast': 'rel'}
MARGIN = {'anova': 'ratio', 'coset_scan': 'ratio', 'contrast': 'shift'}
CELL = re.compile(r'^s(\d+)(a?)_(cov|nocov)$')


def load_runs(root: Path) -> pd.DataFrame:
    """One row per issue time of every complete run under root."""
    rows = []
    for f in sorted(root.glob('*/*/*/seed_*/stage1_summary.json')):
        model, origin, cell, seed = f.parts[-5], f.parts[-4], f.parts[-3], f.parts[-2]
        m = CELL.match(cell)
        if not m:
            continue                                  # e.g. ad-hoc *_cm runs
        d = json.load(open(f))
        key = next((k for k in d if k.startswith('issue_') and k.endswith('_table')), None)
        if key is None:
            continue
        P = int(d['period'])
        for r in d[key]:
            rows.append({'model': model, 'origin': origin, 'cell': cell,
                         'stride': int(m.group(1)), 'anchor': 'end' if m.group(2) else 'start',
                         'cov': m.group(3), 'seed': int(seed.split('_')[1]), 'period': P,
                         'g': gcd(int(m.group(1)), P), 'issue': int(r[key.replace('_table', '')]),
                         'residue': int(r['phase']), 'trained': bool(r['trained']),
                         'loss': float(r['mean_rmsse'])})
    return pd.DataFrame(rows)


def run_effects(runs: pd.DataFrame, suspect_set, P) -> pd.DataFrame:
    """Per-run L1 effect sizes (statistics only; n_perm=1)."""
    out = []
    for (model, cov, cell, origin, seed), d in runs.groupby(['model', 'cov', 'cell', 'origin', 'seed']):
        d = d.sort_values('issue')
        o = phase_stratified_test(d.loss.to_numpy(), d.residue.to_numpy(), P,
                                  trained=suspect_set, n_perm=1)
        out.append({'model': model, 'cov': cov, 'cell': cell, 'origin': origin, 'seed': seed,
                    **{st: o[st][k] for st, k in STATS.items()}})
    return pd.DataFrame(out)


def l1_pooled(runs, P, trained, n_perm, seed):
    """L1 with blocks = runs (each run one cycle of issue times)."""
    runs = runs.sort_values(['origin', 'seed', 'issue'])
    o = phase_stratified_test(runs.loss.to_numpy(), runs.residue.to_numpy(), P,
                              trained=trained, n_perm=n_perm, seed=seed,
                              blocks=(runs.origin + '/' + runs.seed.astype(str)).to_numpy())
    return o


def fmt_p(p):
    return f'{p:.4f}' if p >= 1e-4 else f'{p:.1e}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='artifacts/stride/nn5')
    ap.add_argument('--out', default='artifacts/detection/phase_test_nn5.md')
    ap.add_argument('--n-perm', type=int, default=9999)
    ap.add_argument('--n-perm-bound', type=int, default=1999)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    df = load_runs(root)
    if df.empty:
        raise SystemExit(f'no runs under {root}')
    P = int(df.period.iloc[0])
    coprime = sorted(df.loc[df.g == 1, 'cell'].unique())
    suspects = sorted(df.loc[df.g > 1, 'cell'].unique())
    tsets = {c: sorted(df.loc[(df.cell == c) & df.trained, 'residue'].unique()) for c in suspects}
    common = sorted({tuple(v) for v in tsets.values()})
    if len(common) != 1:
        raise SystemExit(f'suspect cells train on different residue sets: {tsets}')
    tr = [int(i) for i in common[0]]
    n_runs = df.groupby(['model', 'cell', 'origin', 'seed']).ngroups
    parts = root.resolve().parts
    shown_root = (Path(*parts[parts.index('artifacts'):]) if 'artifacts' in parts else root)

    md = ['# Stride-aliasing detection test on the NN5 stride study', '',
          f'Generated by `scripts/phase_test_apply.py` from `{shown_root}` (read-only; no '
          'retraining). '
          f'{n_runs} runs, period P = {P}, loss = per-issue-day mean RMSSE over series, '
          f'{df.groupby(["model", "cell", "origin", "seed"]).size().iloc[0]} issue days per run. '
          f'Coprime cells: {coprime}; suspect (g > 1) cells: {suspects}, all trained on residue(s) '
          f'{tr}.  alpha = {a.alpha}.', '']

    # s7a identical to s7?
    notes = []
    for cell in suspects:
        if cell.startswith('s7a'):
            twin = cell.replace('s7a', 's7')
            x = df[df.cell == cell].set_index(['model', 'origin', 'seed', 'issue']).loss
            y = df[df.cell == twin].set_index(['model', 'origin', 'seed', 'issue']).loss
            j = x.index.intersection(y.index)
            same = np.allclose(x[j], y[j])
            notes.append(f'- `{cell}` vs `{twin}`: per-issue-day losses '
                         f'{"IDENTICAL in every run" if same else "differ"} '
                         f'({len(j)} issue days compared)'
                         + ('; it is therefore a duplicate of the start-anchored cell, not an '
                            'independent replication, and is left out of the summary counts '
                            '(why the two grids train identically is not checked here).'
                            if same else '.'))
    summary_at = len(md)
    if notes:
        md += ['## Note on the end-anchored cells', ''] + notes + ['']

    # ---------------- L2: control-calibrated ----------------
    eff = run_effects(df, tr, P)

    def l2_cols(t, c):
        cols = {}
        for st in STATS:
            r = control_calibrated_test(t[st], c[st], test_strata=t.origin,
                                        control_strata=c.origin, n_perm=a.n_perm, seed=a.seed)
            b = control_effect_bound(t[st], c[st], alpha=a.alpha, margin_type=MARGIN[st],
                                     test_strata=t.origin, control_strata=c.origin,
                                     n_perm=a.n_perm_bound, seed=a.seed)
            cols[f'{st}_eff'] = round(r['test_mean'], 3)
            cols[f'{st}_ctrl'] = round(r['control_mean'], 3)
            cols[f'{st}_p'] = r['p_value']
            cols[f'{st}_lb'] = b
        return cols

    rows, size_rows = [], []
    for (model, cov), e in eff.groupby(['model', 'cov']):
        cop = [c for c in coprime if c.endswith('_' + cov)]
        ctrl = e[e.cell.isin(cop)]
        for cell in [c for c in suspects if c.endswith('_' + cov)]:
            t = e[e.cell == cell]
            rows.append({'model': model, 'cov': cov, 'suspect': cell, 'n_suspect_runs': len(t),
                         'n_control_runs': len(ctrl), **l2_cols(t, ctrl)})
        if len(cop) == 2:
            x, y = e[e.cell == cop[0]], e[e.cell == cop[1]]
            r1, r2 = l2_cols(x, y), l2_cols(y, x)
            row = {'model': model, 'cov': cov, 'pair': f'{cop[0]} / {cop[1]}'}
            for st in STATS:
                row[f'{st}_eff'] = r1[f'{st}_eff']
                row[f'{st}_eff2'] = r2[f'{st}_eff']
                # two-sided: neither coprime stride should look "more phase-dependent"
                row[f'{st}_p'] = min(1.0, 2 * min(r1[f'{st}_p'], r2[f'{st}_p']))
                lbs = [v for v in (r1[f'{st}_lb'], r2[f'{st}_lb']) if v is not None]
                row[f'{st}_lb'] = max(lbs) if lbs else None
            size_rows.append(row)
    l2, l2s = pd.DataFrame(rows), pd.DataFrame(size_rows)
    p_raw = {'l2': l2[[f'{st}_p' for st in STATS]].copy(),
             'l2s': l2s[[f'{st}_p' for st in STATS]].copy()}
    lb_raw = {'l2': l2[[f'{st}_lb' for st in STATS]].copy(),
              'l2s': l2s[[f'{st}_lb' for st in STATS]].copy()}
    for t in (l2, l2s):
        for st in STATS:
            t[f'{st}_p'] = t[f'{st}_p'].map(fmt_p)
            t[f'{st}_lb'] = t[f'{st}_lb'].map(
                lambda v: '-' if v is None or pd.isna(v) else f'{v:.2f}')

    def rej_summary(k):
        p = p_raw[k]
        return ', '.join(f'{st}: {int((p[f"{st}_p"] <= a.alpha).sum())}/{len(p)}' for st in STATS)

    def lb_stat(k, st, fn):
        v = [0.0 if (x is None or pd.isna(x)) else float(x) for x in lb_raw[k][f'{st}_lb']]
        return f'{fn(v):.2f}'

    md += ['## L2 (recommended): suspect cell vs coprime controls of the same family', '',
           'Per run, the L1 effect sizes: `anova` = RMS dispersion of the 7 issue-day losses / '
           'their mean (black box), `coset_scan` = (mean of the rest - the best weekday) / mean '
           '(black box; for prime P the cosets are single weekdays), `contrast` = (untrained - '
           f'trained {tr}) / mean (known trained set; the controls use the same weekday).  '
           'Suspect runs vs the coprime runs (s5 + s8) of the same family and covariate setting; '
           'labels exchanged within origin strata (3 suspect + 6 control runs per origin: '
           f'C(9,3) = 84 splits each); one-sided, n_perm = {a.n_perm}.  `_eff` / `_ctrl` = mean '
           'effect of the suspect / control runs; `_p` = exact-exchangeability p; `_lb` = '
           f'one-sided {100 * (1 - a.alpha):.0f}% lower confidence bound from '
           '`control_effect_bound` (anova, coset_scan: RATIO suspect / control; contrast: SHIFT '
           'in relative-loss units; `-` = not even ratio 1 / shift 0 rejected).', '',
           l2.to_markdown(index=False), '',
           f'Rejections at alpha = {a.alpha} (exact null): {rej_summary("l2")}.  Smallest lower '
           f'bound over suspects: anova ratio {lb_stat("l2", "anova", min)}, coset_scan ratio '
           f'{lb_stat("l2", "coset_scan", min)}, contrast shift {lb_stat("l2", "contrast", min)}.',
           '',
           '### Real-data size check: coprime vs coprime (s5 vs s8)', '',
           'Neither stride is aliased, so a test of ALIASING should not reject.  `_eff` / '
           '`_eff2` = mean effect of the first / second cell; `_p` = two-sided exact-null p '
           '(2 x the smaller one-sided p; 3 vs 3 runs per origin, 20 splits each); `_lb` = the '
           'larger of the two one-sided lower bounds (how far apart two coprime strides look; '
           '`-` = none).', '',
           l2s.to_markdown(index=False), '',
           f'Rejections at alpha = {a.alpha} (exact null): {rej_summary("l2s")}.  Largest '
           f'coprime-pair lower bound: anova ratio {lb_stat("l2s", "anova", max)}, coset_scan '
           f'ratio {lb_stat("l2s", "coset_scan", max)}, contrast shift '
           f'{lb_stat("l2s", "contrast", max)}.', '',
           'Reading: the exact-exchangeability null is too strict on real data (two coprime '
           'strides can differ detectably in how phase-dependent they are), so the decision '
           'should use the relevance margin: declare aliasing when the lower bound clears what '
           'coprime strides produce among themselves.', '']

    # ---------------- L1: within-cell permutation, runs as blocks ----------------
    l1 = []
    for (model, cov, cell), d in df.groupby(['model', 'cov', 'cell']):
        o = l1_pooled(d, P, tr, a.n_perm, a.seed)
        single = []
        for _, dr in d.groupby(['origin', 'seed']):
            dr = dr.sort_values('issue')
            single.append(phase_stratified_test(dr.loss.to_numpy(), dr.residue.to_numpy(), P,
                                                trained=tr, n_perm=a.n_perm,
                                                seed=a.seed)['contrast']['p_value'])
        l1.append({'model': model, 'cov': cov, 'cell': cell,
                   'g': int(d.g.iloc[0]), 'runs': d.groupby(['origin', 'seed']).ngroups,
                   'anova_p': fmt_p(o['anova']['p_value']),
                   'coset_scan_p': fmt_p(o['coset_scan']['p_value']),
                   'best_weekday_hat': o['coset_scan']['trained_hat'],
                   'contrast_rel': round(o['contrast']['rel'], 3),
                   'contrast_p': fmt_p(o['contrast']['p_value']),
                   'min_single_run_contrast_p': round(min(single), 3),
                   '_p': {st: o[st]['p_value'] for st in STATS}})
    l1 = pd.DataFrame(l1)
    l1_p = l1.pop('_p')

    # ---------------- summary by model family ----------------
    dup = {c for c in suspects if c.startswith('s7a')}    # identical to s7 on NN5
    summ = []
    for model in sorted(df.model.unique()):
        m1 = (l1.model == model).to_numpy()
        al = m1 & l1.cell.isin([c for c in suspects if c not in dup]).to_numpy()
        co = m1 & l1.cell.isin(coprime).to_numpy()
        r = {'model': model}
        for st in STATS:
            p = np.array([x[st] for x in l1_p])
            r[f'L1 {st}: aliased'] = f'{int((p[al] <= a.alpha).sum())}/{int(al.sum())}'
            r[f'L1 {st}: coprime'] = f'{int((p[co] <= a.alpha).sum())}/{int(co.sum())}'
        sel = ((l2.model == model) & ~l2.suspect.isin(dup)).to_numpy()
        pr = p_raw['l2'][sel]
        prs = p_raw['l2s'][(l2s.model == model).to_numpy()]
        for st in ('coset_scan', 'contrast'):
            r[f'L2 {st} exact: aliased'] = f'{int((pr[f"{st}_p"] <= a.alpha).sum())}/{len(pr)}'
            r[f'L2 {st} exact: s5-vs-s8'] = f'{int((prs[f"{st}_p"] <= a.alpha).sum())}/{len(prs)}'
        summ.append(r)
    summ = pd.DataFrame(summ).set_index('model').T.reset_index().rename(columns={'index': 'test'})
    md[summary_at:summary_at] = [
        '## Summary: rejections at alpha = %g by model family' % a.alpha, '',
        'Aliased = s7, s14 (g = 7) x {cov, nocov}; coprime = s5, s8 (g = 1) x {cov, nocov}; '
        's7a is left out of the counts (identical to s7, below).  L1 = within-model permutation '
        '(runs of a cell pooled as blocks; for coprime cells the contrast uses the weekday the '
        'aliased cells train on).  L2 exact = suspect runs vs coprime runs; for coprime cells '
        'the L2 row is s5 vs s8 (two-sided).  Details and confidence bounds below.', '',
        summ.to_markdown(index=False), '']
    md += ['## L1: within-model permutation, runs pooled as blocks (rotation null)', '',
           'Blocks = runs (origin x seed, one week of issue days each); residue labels rotated '
           f'independently per block; n_perm = {a.n_perm}.  `contrast` uses residue(s) {tr} for '
           'every cell (for coprime cells this is the weekday the aliased cells train on).  '
           '`min_single_run_contrast_p`: the best a single run can do alone (>= 1/7).', '',
           l1.to_markdown(index=False), '',
           'Reading: L1 tests "no issue-phase dependence".  If it also rejects for the coprime '
           'cells, the pooled weekday is intrinsically special (or the coprime models have '
           'their own phase effects) and only L2 speaks to aliasing.', '']
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
