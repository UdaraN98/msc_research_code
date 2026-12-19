"""
Analysis of the reviewer-requested runs, as pre-specified in
artifacts/stride_study/PRESPEC_REVIEW_EXPERIMENTS.md.

Reads stage1_summary.json files only (read-only) and writes one markdown table per
block: cell means, the paired aliased-minus-coprime differences (P1, P2) with exact
one-sided sign-flip p-values, rotation counts (P3), the on-phase comparison (P4),
weekday-only cells (P5) and the seed SD of the covariate effect (P6).  Holm
correction covers the confirmatory set only: NN5 O3 and electricity O3 (unit: seed)
and the nine other M5 stores (unit: store).

  python scripts/confirmatory_check.py --root artifacts/review_runs/runs \
      --root artifacts/stride --root artifacts/stride_cuda

A (dataset, store, family, origin, cell, seed) found under several roots is counted
once, from the first root given.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED_ORDER = ('O1', 'O2', 'O3', 'O4', 'O5')
ALIASED = {'m5': 's7', 'nn5': 's7', 'electricity': 's24'}
COPRIME = {'m5': ('s5',), 'nn5': ('s5',), 'electricity': ('s25', 's23')}
N_PER_STORE = 6                    # 3 seeds x 2 windows
N_CONFIRMATORY = 24
M5_SHIFT = 5                       # -2 days, written mod 7
KEY = ['dataset', 'store', 'model', 'origin', 'cell', 'seed']


def load(roots) -> pd.DataFrame:
    rows = []
    for rank, root in enumerate(roots):
        for p in sorted(Path(root).rglob('stage1_summary.json')):
            rel = p.relative_to(root).parts
            if len(rel) < 4 or any(x.startswith(('_', '.')) for x in rel):
                continue
            origin, cell, sd = rel[-4:-1]
            if not (sd.startswith('seed_') and origin in SEED_ORDER):
                continue
            s = json.loads(p.read_text())
            ds = s.get('dataset', 'm5')
            # the oldest Mamba summaries predate the 'model' key; their layout is
            # <root>/<origin>/<cell>/seed_<n>
            r = {'dataset': ds, 'store': s.get('store') or ('CA_1' if ds == 'm5' else '-'),
                 'model': s.get('model', 'mamba_global'), 'origin': origin, 'cell': cell,
                 'seed': int(sd[5:]), 'rank': rank, 'path': str(p)}
            if (s.get('origin', origin), s.get('seed', r['seed'])) != (origin, r['seed']):
                raise ValueError(f'{p}: directory and summary disagree')
            if ds == 'm5':
                r.update(err=s['wrmsse'], shift_ok=(s['best_shift'] % 7 == M5_SHIFT))
            else:
                r.update(err=s['mean_rmsse'], err_on=s['mean_rmsse_trained'],
                         err_off=s['mean_rmsse_untrained'], shift_frac=s['shift_match_frac'])
                table = s.get('issue_day_table') or s.get('issue_hour_table')
                r['by_issue'] = [t['mean_rmsse'] for t in table]
                r['trained'] = [bool(t['trained']) for t in table]
            rows.append(r)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    return (d.sort_values(KEY + ['rank']).drop_duplicates(KEY, keep='first')
            .drop(columns='rank').reset_index(drop=True))


def sign_flip_p(x) -> float:
    """Exact one-sided p for mean(x) > 0 over all 2^n sign patterns."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return float('nan')
    signs = np.array(list(itertools.product((1, -1), repeat=n)))
    return float((signs @ x >= x.sum() - 1e-12).mean())


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * np.asarray(p)[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def by_seed(g: pd.DataFrame, cells, col='err') -> pd.Series:
    """Seed-indexed values, averaged over `cells` (seeds that have all of them)."""
    t = g[g['cell'].isin(cells)].pivot(index='seed', columns='cell', values=col)
    return t.reindex(columns=list(cells)).dropna().mean(axis=1)


def contrasts(d: pd.DataFrame, suffix_pairs=(('P1', 'nocov'), ('P2', 'cov'), ('P5', 'wd'))):
    rows = []
    for (ds, st, m, o), g in d.groupby(['dataset', 'store', 'model', 'origin']):
        for name, suf in suffix_pairs:
            a = by_seed(g, [f'{ALIASED[ds]}_{suf}'])
            b = by_seed(g, [f'{c}_{suf}' for c in COPRIME[ds]])
            x = (a - b).dropna()
            if x.empty:
                continue
            rows.append({'prediction': name, 'dataset': ds, 'store': st, 'model': m,
                         'origin': o, 'n_seeds': len(x), 'aliased': a[x.index].mean(),
                         'coprime': b[x.index].mean(), 'diff': x.mean(), 'sd': x.std(),
                         'n_as_predicted': int((x > 0).sum()), 'p': sign_flip_p(x)})
    return pd.DataFrame(rows)


def store_contrasts(d: pd.DataFrame) -> pd.DataFrame:
    """P1/P2 on the other M5 stores: one difference per store (mean over its seeds and
    windows), tested over stores.  Only stores with every pre-specified run count."""
    m = d[(d['dataset'] == 'm5') & (d['store'] != 'CA_1') & d['origin'].isin(['O1', 'O2'])
          & (d['model'] != 'mamba_global')]
    rows = []
    for (model,), g in m.groupby(['model']):
        for name, suf in (('P1', 'nocov'), ('P2', 'cov')):
            t = (g[g['cell'].isin([f's7_{suf}', f's5_{suf}'])]
                 .pivot_table(index=['store', 'origin', 'seed'], columns='cell', values='err')
                 .reindex(columns=[f's7_{suf}', f's5_{suf}']).dropna())
            full = t.groupby('store').size()
            s = t.groupby('store').mean()[full == N_PER_STORE]
            if s.empty:
                continue
            x = s[f's7_{suf}'] - s[f's5_{suf}']
            rows.append({'prediction': name, 'dataset': 'm5 stores', 'store': 'other',
                         'model': model, 'origin': 'O1+O2', 'n_units': len(x),
                         'aliased': s[f's7_{suf}'].mean(), 'coprime': s[f's5_{suf}'].mean(),
                         'diff': x.mean(), 'sd': x.std(), 'n_as_predicted': int((x > 0).sum()),
                         'p': sign_flip_p(x)})
    return pd.DataFrame(rows)


def on_phase(d: pd.DataFrame) -> pd.DataFrame:
    """P4: aliased model on its trained phase vs the coprime one, no covariates."""
    rows = []
    for (ds, st, m, o), g in d.groupby(['dataset', 'store', 'model', 'origin']):
        if ds == 'm5':
            a, b = by_seed(g, ['s7a_nocov']), by_seed(g, ['s5_nocov'])
        else:
            al = g[g['cell'] == f'{ALIASED[ds]}_nocov'].set_index('seed')
            if al.empty:
                continue
            mask = np.array(al['trained'].iloc[0])
            # per-issue RMSSEs averaged, for both models on the same issue times
            on = g.assign(v=[np.mean(np.array(x)[mask]) for x in g['by_issue']])
            a = by_seed(on, [f'{ALIASED[ds]}_nocov'], 'v')
            b = by_seed(on, [f'{c}_nocov' for c in COPRIME[ds]], 'v')
        x = (a - b).dropna()
        if len(x):
            rows.append({'dataset': ds, 'store': st, 'model': m, 'origin': o,
                         'n_seeds': len(x), 'aliased_on_phase': a[x.index].mean(),
                         'coprime': b[x.index].mean(), 'diff': x.mean(),
                         'n_as_predicted': int((x <= 0).sum())})
    return pd.DataFrame(rows)


def rotation(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, st, m, o), g in d[d['cell'] == d['dataset'].map(ALIASED) + '_nocov'].groupby(
            ['dataset', 'store', 'model', 'origin']):
        hit = g['shift_ok'].mean() if ds == 'm5' else g['shift_frac'].mean()
        rows.append({'dataset': ds, 'store': st, 'model': m, 'origin': o,
                     'n_runs': len(g), 'share_with_predicted_shift': float(hit)})
    return pd.DataFrame(rows)


def cov_effect(d: pd.DataFrame) -> pd.DataFrame:
    """Covariate effect by stride: mean and across-seed SD (P6); wd where run."""
    rows = []
    for (ds, st, m, o), g in d.groupby(['dataset', 'store', 'model', 'origin']):
        for s in sorted({c.split('_')[0] for c in g['cell']}):
            for suf in ('cov', 'wd'):
                x = (by_seed(g, [f'{s}_{suf}']) - by_seed(g, [f'{s}_nocov'])).dropna()
                if len(x):
                    rows.append({'dataset': ds, 'store': st, 'model': m, 'origin': o,
                                 'stride': s, 'covariates': suf, 'n_seeds': len(x),
                                 'mean_effect': x.mean(), 'sd': x.std(), 'min': x.min(),
                                 'max': x.max()})
    return pd.DataFrame(rows)


def md(df, digits=4):
    return df.to_markdown(index=False, floatfmt=f'.{digits}f') if len(df) else '(no runs yet)'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', action='append', required=True)
    ap.add_argument('--out', default=str(ROOT / 'artifacts/stride_study/review_experiments.md'))
    a = ap.parse_args(argv)
    d = load(a.root)
    if d.empty:
        sys.exit('no completed runs')
    c = contrasts(d)
    conf = c[c['dataset'].isin(['nn5', 'electricity']) & (c['origin'] == 'O3')
             & c['prediction'].isin(['P1', 'P2'])].rename(columns={'n_seeds': 'n_units'})
    conf = pd.concat([x for x in (conf, store_contrasts(d)) if len(x)] or [conf],
                     ignore_index=True)
    if len(conf):
        conf['p_holm'] = holm(conf['p'].to_numpy())
        conf['confirmed'] = conf['p_holm'] < 0.05
    cells = (d.groupby(['dataset', 'store', 'model', 'origin', 'cell'])['err']
             .agg(['count', 'mean', 'std']).reset_index())
    note = ('' if len(conf) == N_CONFIRMATORY else
            f'\n**Incomplete: {len(conf)} of the {N_CONFIRMATORY} pre-specified tests have runs; the '
            'Holm correction is not final.**\n')
    L = ['# Reviewer-requested experiments', '',
         'Generated by `scripts/confirmatory_check.py` from '
         f'{len(d)} runs. Predictions and test: `PRESPEC_REVIEW_EXPERIMENTS.md`.', '',
         '## Confirmatory tests (NN5 O3, electricity O3: unit = seed; other M5 stores: unit = store)', note,
         md(conf), '', '## Aliased minus coprime, every window (P1, P2, P5)', '',
         'p is uncorrected and descriptive here.', '', md(c), '',
         '## Rotation (P3)', '', md(rotation(d), 3), '', '## On-phase comparison (P4)', '',
         md(on_phase(d)), '', '## Covariate effect by stride (P6)', '', md(cov_effect(d)), '',
         '## Cell means', '', md(cells), '']
    Path(a.out).write_text('\n'.join(L))
    print(f'{len(d)} runs -> {a.out}')
    if len(conf):
        print(conf[['prediction', 'dataset', 'model', 'n_units', 'diff', 'p', 'p_holm',
                    'confirmed']].to_string(index=False))


if __name__ == '__main__':
    main()
