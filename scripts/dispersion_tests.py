"""
Is the covariate effect less stable at an aliased stride?  (Review of 19 Dec,
concern 6, and concern 2's request for a store-level unit.)

effect = WRMSSE(covariates) - WRMSSE(none), stride 7 (aliased) against stride 5
(coprime), per model family.  Two units of replication:

  seed   store CA_1, five seeds; a seed's effect is averaged over its windows.
         Reported for O1+O2 (the windows of the paper) and, separately, for the
         new windows O4+O5 as a replication.
  store  the ten M5 stores; a store's effect is averaged over seeds 1, 7, 42 and
         windows O1, O2 (the seeds and windows every store has).

Tests of SD(stride 7) / SD(stride 5), all one-sided (larger at stride 7):
  perm_raw      permutation of the raw effects (what the first draft reported);
                the difference in means leaks into the null
  perm_centred  each arm centred on its own mean before permuting, so only
                the spread is compared
  brown_forsythe  Levene's test about the median (two-sided, scipy), halved
                when the observed ratio is > 1
Exact over all splits when there are at most 20,000, else 20,000 random ones.
Also: in how many stores is the across-seed SD larger at stride 7 (sign test).

  .venv/bin/python scripts/dispersion_tests.py   ->  artifacts/stride_study/dispersion_tests.md
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'artifacts/stride_study/dispersion_tests.md'
FAMILIES = ['mamba_global', 'mlp_global', 'lstm_global', 's4_global', 'patchtst_global']
CELLS = {'s7_cov', 's7_nocov', 's5_cov', 's5_nocov'}
STORE_SEEDS = {1, 7, 42}


def load() -> pd.DataFrame:
    rows = []

    def add(p: Path, store, fam, origin, cell, seed):
        if cell in CELLS:
            w = json.loads(p.read_text()).get('wrmsse')
            if w is not None:
                rows.append(dict(store=store, model=fam, origin=origin, stride=int(cell[1]),
                                 cov=cell.endswith('_cov'), seed=int(seed[5:]), wrmsse=w))
    S, C, R = (ROOT / 'artifacts/stride', ROOT / 'artifacts/stride_cuda',
               ROOT / 'artifacts/review_runs/runs')
    for root in (S, C):                                             # CA_1 Mamba
        for p in root.glob('O*/*/seed_*/stage1_summary.json'):
            o, c, s = p.parts[-4:-1]
            add(p, 'CA_1', 'mamba_global', o, c, s)
    for root in (S, C, R):
        for fam in FAMILIES:
            for p in (root / fam).glob('O*/*/seed_*/stage1_summary.json'):
                o, c, s = p.parts[-4:-1]
                add(p, 'CA_1', fam, o, c, s)
    for p in (R / 'stores').glob('*/*/O*/*/seed_*/stage1_summary.json'):
        st, fam, o, c, s = p.parts[-6:-1]
        add(p, st, fam, o, c, s)
    d = pd.DataFrame(rows).drop_duplicates(['store', 'model', 'origin', 'stride', 'cov', 'seed'])
    w = d.pivot_table(index=['store', 'model', 'origin', 'stride', 'seed'], columns='cov',
                      values='wrmsse').dropna().reset_index()
    w['effect'] = w[True] - w[False]
    return w[['store', 'model', 'origin', 'stride', 'seed', 'effect']]


def _splits(n, k, rng):
    if math.comb(n, k) <= 20000:
        return itertools.combinations(range(n), k), True
    return (tuple(rng.choice(n, k, replace=False)) for _ in range(20000)), False


def sd_ratio_tests(a: np.ndarray, b: np.ndarray) -> dict:
    sd = lambda x: np.std(x, ddof=1)
    obs = sd(a) / max(sd(b), 1e-12)
    out = dict(n7=len(a), n5=len(b), mean7=a.mean(), mean5=b.mean(), sd7=sd(a), sd5=sd(b),
               ratio=obs)
    for name, (x, y) in (('perm_raw', (a, b)), ('perm_centred', (a - a.mean(), b - b.mean()))):
        pooled = np.concatenate([x, y])
        n, k = len(pooled), len(x)
        it, exact = _splits(n, k, np.random.default_rng(0))
        hits = tot = 0
        for c in it:
            m = np.zeros(n, bool); m[list(c)] = True
            hits += sd(pooled[m]) / max(sd(pooled[~m]), 1e-12) >= obs - 1e-12
            tot += 1
        out[name] = hits / tot
        out['exact'] = exact
    p2 = stats.levene(a, b, center='median').pvalue
    out['brown_forsythe'] = p2 / 2 if obs > 1 else 1 - p2 / 2
    return out


def seed_level(w, origins):
    x = w[(w.store == 'CA_1') & w.origin.isin(origins)]
    rows = []
    for fam, g in x.groupby('model'):
        lvl = g.groupby(['stride', 'seed'])['effect'].mean()
        if 7 not in lvl.index.get_level_values(0) or 5 not in lvl.index.get_level_values(0):
            continue
        a, b = lvl.loc[7].to_numpy(), lvl.loc[5].to_numpy()
        if min(len(a), len(b)) >= 3:
            rows.append(dict(model=fam, windows='+'.join(origins), **sd_ratio_tests(a, b)))
    return pd.DataFrame(rows)


def store_level(w):
    x = w[w.origin.isin(['O1', 'O2']) & w.seed.isin(STORE_SEEDS)]
    rows, within = [], []
    for fam, g in x.groupby('model'):
        lvl = g.groupby(['stride', 'store'])['effect'].mean()
        a, b = lvl.loc[7], lvl.loc[5]
        common = a.index.intersection(b.index)
        if len(common) >= 5:
            rows.append(dict(model=fam, n_stores=len(common),
                             **sd_ratio_tests(a[common].to_numpy(), b[common].to_numpy())))
        # within each store: across-seed SD of the seed's (window-averaged) effect
        s = g.groupby(['store', 'stride', 'seed'])['effect'].mean().groupby(['store', 'stride']).std()
        s = s.unstack('stride').dropna()
        if len(s):
            k = int((s[7] > s[5]).sum())
            within.append(dict(model=fam, n_stores=len(s), stores_sd7_larger=k,
                               median_ratio=float((s[7] / s[5]).median()),
                               sign_test_p=stats.binomtest(k, len(s), 0.5, 'greater').pvalue))
    return pd.DataFrame(rows), pd.DataFrame(within)


def main():
    w = load()
    md = lambda df: df.to_markdown(index=False, floatfmt='.4f')
    s12, s45 = seed_level(w, ['O1', 'O2']), seed_level(w, ['O4', 'O5'])
    st, within = store_level(w)
    text = ['# Dispersion of the covariate effect, stride 7 against stride 5', '',
            'Generated by `scripts/dispersion_tests.py`; tests are defined in its docstring.', '',
            '## Seed as the unit (store CA_1), windows O1+O2', '', md(s12), '',
            '## Seed as the unit (store CA_1), new windows O4+O5', '', md(s45), '',
            '## Store as the unit (ten stores; seeds 1, 7, 42; O1+O2)', '', md(st), '',
            '## Within each store: is the across-seed SD larger at stride 7?', '', md(within), '']
    OUT.write_text('\n'.join(text))
    print('\n'.join(text))


if __name__ == '__main__':
    main()
