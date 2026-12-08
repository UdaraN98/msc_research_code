"""
Across-seed dispersion of the calendar-covariate effect (paper Prop. 2 test).

Prop. 2 predicts that under stride aliasing (g = gcd(s, P) > 1) the covariate
effect is not identified, so it should vary across training seeds; with a
coprime stride it should be stable.  The unit of replication is the SEED
(O1 and O2 reuse the same seeds), so this script:

  1. computes delta = metric(cov) - metric(nocov) per (stride, origin, seed);
  2. averages over origins -> one value per (stride, seed);
  3. reports the across-seed SD per stride and the variance ratio
     aliased / coprime, with a Brown-Forsythe test on the seed-level values
     and an exact permutation test of the SD ratio (labels shuffled over the
     pooled seed-level values);
  4. reports how well a seed's delta at O1 predicts its delta at O2
     (if the seed sets the effect, it should replicate across origins even
     though the two origins train on different data).

Reads stage1_summary.json files only.  Usage:

  .venv/bin/python scripts/covariate_dispersion.py            # M5 Mamba + NN5 families
  .venv/bin/python scripts/covariate_dispersion.py --out artifacts/stride_study/covariate_dispersion.md
"""
import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PERIOD = 7


def _load(path: Path, metric: str):
    d = json.loads(path.read_text())
    v = d.get(metric)
    return None if v is None else float(v)


def discover(stride_root: Path) -> pd.DataFrame:
    """Rows: dataset, model, origin, stride, cov, seed, value."""
    rows = []
    pat = re.compile(r'^s(\d+)_(cov|nocov)$')
    for p in sorted(stride_root.rglob('stage1_summary.json')):
        rel = p.relative_to(stride_root).parts
        if rel[0].startswith('_'):
            continue                                   # archives
        if rel[0] in ('nn5', 'electricity'):
            dataset, model, origin, cell, seed = rel[0], rel[1], rel[2], rel[3], rel[4]
            metric = 'mean_rmsse'
        elif rel[0].startswith('O'):
            dataset, model, origin, cell, seed = 'm5', 'mamba_global', rel[0], rel[1], rel[2]
            metric = 'wrmsse'
        else:
            dataset, model, origin, cell, seed = 'm5', rel[0], rel[1], rel[2], rel[3]
            metric = 'wrmsse'
        m = pat.match(cell)
        if not m or not seed.startswith('seed_'):
            continue                                   # remedy / count-matched cells
        v = _load(p, metric)
        if v is None:
            continue
        rows.append(dict(dataset=dataset, model=model, origin=origin,
                         stride=int(m.group(1)), cov=m.group(2) == 'cov',
                         seed=int(seed[5:]), value=v))
    return pd.DataFrame(rows)


def deltas(runs: pd.DataFrame) -> pd.DataFrame:
    key = ['dataset', 'model', 'stride', 'origin', 'seed']
    w = runs.pivot_table(index=key, columns='cov', values='value').dropna()
    w = w.rename(columns={True: 'cov', False: 'nocov'}).reset_index()
    w['delta'] = w['cov'] - w['nocov']
    w['g'] = [math.gcd(int(s), PERIOD) for s in w['stride']]
    return w


def _perm_sd_ratio(a: np.ndarray, b: np.ndarray, n_max: int = 20000, seed: int = 0):
    """One-sided p for SD(a)/SD(b) >= observed, labels permuted over a ∪ b."""
    pooled = np.concatenate([a, b])
    obs = np.std(a, ddof=1) / max(np.std(b, ddof=1), 1e-12)
    n, k = len(pooled), len(a)
    combos = list(itertools.combinations(range(n), k)) if math.comb(n, k) <= n_max else None
    if combos is None:
        rng = np.random.default_rng(seed)
        combos = [tuple(rng.choice(n, k, replace=False)) for _ in range(n_max)]
    hits = 0
    for c in combos:
        mask = np.zeros(n, bool); mask[list(c)] = True
        r = np.std(pooled[mask], ddof=1) / max(np.std(pooled[~mask], ddof=1), 1e-12)
        hits += r >= obs - 1e-12
    return obs, hits / len(combos)


def summarise(d: pd.DataFrame):
    seed_lvl = (d.groupby(['dataset', 'model', 'stride', 'g', 'seed'])['delta']
                .agg(['mean', 'count']).reset_index()
                .rename(columns={'mean': 'delta', 'count': 'n_origins'}))
    per_stride = (seed_lvl.groupby(['dataset', 'model', 'stride', 'g'])['delta']
                  .agg(n_seeds='count', mean='mean', sd=lambda x: np.std(x, ddof=1),
                       min='min', max='max').reset_index())
    tests = []
    for (ds, mdl), grp in seed_lvl.groupby(['dataset', 'model']):
        ali = grp[grp.g > 1]['delta'].to_numpy()
        cop = grp[grp.g == 1]['delta'].to_numpy()
        if len(ali) < 2 or len(cop) < 2:
            continue
        bf = stats.levene(ali, cop, center='median')
        ratio, p_perm = _perm_sd_ratio(ali, cop)
        # Does a seed's effect replicate across origins? (aliased strides only)
        o = d[(d.dataset == ds) & (d.model == mdl) & (d.g > 1)]
        o = o.pivot_table(index=['stride', 'seed'], columns='origin', values='delta').dropna()
        r = (float(np.corrcoef(o.iloc[:, 0], o.iloc[:, 1])[0, 1])
             if o.shape[1] >= 2 and len(o) >= 3 else float('nan'))
        tests.append(dict(dataset=ds, model=mdl, n_aliased=len(ali), n_coprime=len(cop),
                          sd_aliased=np.std(ali, ddof=1), sd_coprime=np.std(cop, ddof=1),
                          sd_ratio=ratio, p_perm=p_perm, p_brown_forsythe=bf.pvalue,
                          r_O1_O2_aliased=r, sign_flips=bool((ali > 0).any() and (ali < 0).any())))
    return seed_lvl, per_stride, pd.DataFrame(tests)


def _md(df, fmt='.4f'):
    return df.to_markdown(index=False, floatfmt=fmt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--stride-root', default=str(ROOT / 'artifacts' / 'stride'))
    ap.add_argument('--out', default=str(ROOT / 'artifacts' / 'stride_study' / 'covariate_dispersion.md'))
    a = ap.parse_args(argv)
    runs = discover(Path(a.stride_root))
    d = deltas(runs)
    seed_lvl, per_stride, tests = summarise(d)
    text = [
        '# Across-seed dispersion of the covariate effect',
        '',
        'delta = metric(cov) − metric(nocov) (WRMSSE for M5, mean RMSSE for NN5); '
        'negative = covariates help.  Seed-level values average the origins, '
        'because O1 and O2 reuse the seeds (the seed is the unit of replication).',
        '',
        '## Variance ratio, aliased (g = 7) vs coprime (g = 1) strides',
        '',
        'p_perm: exact permutation test of SD(aliased)/SD(coprime) over seed-level values '
        '(one-sided).  r_O1_O2: correlation of a seed\'s delta at O1 with its delta at O2, '
        'aliased strides only.',
        '',
        _md(tests, '.3f'),
        '',
        '## Per stride',
        '',
        _md(per_stride),
        '',
        '## Per (stride, origin, seed)',
        '',
        _md(d[['dataset', 'model', 'stride', 'g', 'origin', 'seed', 'nocov', 'cov', 'delta']]
            .sort_values(['dataset', 'model', 'stride', 'seed', 'origin'])),
        '',
    ]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text('\n'.join(text))
    print(_md(tests, '.3f'))
    print()
    print(_md(per_stride))
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
