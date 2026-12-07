"""
Rescore the G15 reconciliation study with the exact-metric WRMSSE test (sprint R2).

The original significance table (artifacts/G15_study/multiseed_dm_vs_bu.csv)
used a Diebold-Mariano test on BOTTOM-LEVEL squared errors, which ignores 11
of the 12 WRMSSE levels and so called trainable `wrmsse` "significantly
better" than bottom-up while it was far worse on WRMSSE (0.87 vs 0.49).

This script recomputes every method's WRMSSE from the saved per-method
forecasts, exactly as scripts/run_reconciliation_study.py scored them:
  origin O3 (test d_1914-1941), train history `trb` = bottom-level rows before
  the validation window (val d_1886-1913 excluded), score window `score_dates`
  = the dates in the forecast files (the first 28 - slot_offset test days),
and tests each method against posthoc_bu with
  * wrmsse_delta_test per seed (circular 7-day block bootstrap of the exact
    WRMSSE difference over test days),
  * paired_delta_summary across the seeds (sign test; Wilcoxon needs n >= 6),
  * a seed-mean bootstrap: the seed-averaged delta, all seeds resampled on the
    same test days (they share the window), Holm-adjusted over methods.

Inputs are read-only.  Writes the markdown to --out (default: this tree's
artifacts/G15_study/r2_significance.md) and a CSV next to it.

Usage:
  python scripts/rescore_reconciliation_r2.py
  python scripts/rescore_reconciliation_r2.py --n-boot 500 --seeds 42,1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m5_baselines.evaluation.metrics import (scaled_sq_errors, wrmsse_from_parts,
                                             wrmsse_parts)
from m5_baselines.evaluation.significance import (holm_adjust, paired_delta_summary,
                                                  wrmsse_contrast_test, wrmsse_delta_test)
from m5_baselines.evaluation.study_io import (REPO_ROOT, load_features, load_hierarchy,
                                              main_checkout_root, origin_frames,
                                              resolve_features)

log = logging.getLogger('rescore_reconciliation_r2')
BASELINE = 'posthoc_bu'
ORIGIN = 'O3'      # run_reconciliation_study.py: test = last 28 days, val = 28 before


def load_forecasts(root: Path, seeds) -> dict:
    """{seed: {method: DataFrame[series_id, date, point_forecast]}}."""
    out = {}
    for s in seeds:
        d = root / f'seed_{s}' / 'forecasts'
        files = sorted(d.glob('*_forecasts.csv'))
        if not files:
            raise FileNotFoundError(f'no forecasts in {d}')
        out[s] = {f.name[:-len('_forecasts.csv')]:
                  pd.read_csv(f, usecols=['series_id', 'date', 'point_forecast'],
                              parse_dates=['date']) for f in files}
    return out


def score_dates_of(fcs: dict, test_days_dates) -> list:
    """The common scored window; must be a prefix of the origin's test dates."""
    sets = {m: tuple(sorted(df['date'].unique())) for m, df in fcs.items()}
    first = sets[BASELINE]
    bad = [m for m, s in sets.items() if s != first]
    if bad:
        raise ValueError(f'methods scored on different dates than {BASELINE}: {bad}')
    test = sorted(pd.to_datetime(test_days_dates))
    if list(first) != test[:len(first)]:
        raise ValueError('score dates are not a prefix of the O3 test window')
    return list(first)


def rescore(fc_by_seed: dict, frames: dict, S, order, levels, n_boot=2000, boot_seed=0):
    """Returns (scores, per_seed_tests, pooled) DataFrames."""
    parts_cache = {}
    scores, tests, Q = [], [], {}
    for seed, fcs in fc_by_seed.items():
        if BASELINE not in fcs:
            raise ValueError(f'seed {seed}: no {BASELINE} forecasts')
        sd = score_dates_of(fcs, frames['test_bottom']['date'].unique())
        key = tuple(sd)
        if key not in parts_cache:
            tb = frames['test_bottom'][frames['test_bottom']['date'].isin(sd)]
            parts_cache[key] = wrmsse_parts(frames['train_bottom'], tb, S, order, levels)
        parts = parts_cache[key]
        for m, df in fcs.items():
            Q[seed, m] = scaled_sq_errors(parts, df)
            scores.append({'seed': seed, 'model': m, 'n_days': len(sd),
                           'wrmsse': wrmsse_from_parts(parts, Q[seed, m])})
        for m in fcs:
            if m == BASELINE:
                continue
            t = wrmsse_delta_test(parts, Q[seed, m], Q[seed, BASELINE],
                                  n_boot=n_boot, seed=boot_seed)
            tests.append({'seed': seed, 'model': m, **{k: t[k] for k in
                          ('delta', 'ci_low', 'ci_high', 'p_value')}})
    scores, tests = pd.DataFrame(scores), pd.DataFrame(tests)

    pooled = []
    seeds = list(fc_by_seed)
    shared = len({tuple(sorted(fc_by_seed[s][BASELINE]['date'].unique())) for s in seeds}) == 1
    for m, g in tests.groupby('model', sort=False):
        s = paired_delta_summary(g['delta'].tolist())
        row = {'model': m, 'n_seeds': s['n'], 'mean_delta': s['mean_delta'],
               'n_better': s['n_model1_better'],
               'n_sig_worse': int(((g['p_value'] < 0.05) & (g['delta'] > 0)).sum()),
               'n_sig_better': int(((g['p_value'] < 0.05) & (g['delta'] < 0)).sum()),
               'sign_p': s['sign_p'], 'wilcoxon_p': s['wilcoxon_p']}
        if shared and all((sd, m) in Q for sd in seeds):
            parts = next(iter(parts_cache.values()))
            k = 1.0 / len(seeds)
            t = wrmsse_contrast_test(
                parts, [x for sd in seeds for x in (Q[sd, m], Q[sd, BASELINE])],
                [c for _ in seeds for c in (k, -k)], n_boot=n_boot, seed=boot_seed)
            row.update(seedmean_ci_low=t['ci_low'], seedmean_ci_high=t['ci_high'],
                       seedmean_p=t['p_value'])
        pooled.append(row)
    pooled = pd.DataFrame(pooled)
    if 'seedmean_p' in pooled:
        pooled['seedmean_p_holm'] = holm_adjust(pooled['seedmean_p'].tolist())
    pooled['verdict'] = pooled.apply(_verdict, axis=1)
    return scores, tests, pooled


def _verdict(r) -> str:
    """Seed-mean exact-metric test (Holm), with per-seed agreement noted."""
    n = r['n_seeds']
    p = r.get('seedmean_p_holm', np.nan)
    if pd.isna(p):
        if r['n_sig_worse'] == n:
            return 'worse (every seed)'
        if r['n_sig_better'] == n:
            return 'better (every seed)'
        return 'n.s.'
    if p >= 0.05:
        return 'n.s.'
    d = 'worse' if r['mean_delta'] > 0 else 'better'
    agree = r['n_sig_worse'] if d == 'worse' else r['n_sig_better']
    return f'{d} ({agree}/{n} seeds p<0.05)'


def old_dm_summary(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    dm = pd.read_csv(path)

    def _summ(g):
        sig = g['p_value'] < 0.05
        better = int((sig & (g['dm_stat'] < 0)).sum())
        worse = int((sig & (g['dm_stat'] > 0)).sum())
        n = len(g)
        if better == n:
            v = 'better (every seed)'
        elif worse == n:
            v = 'worse (every seed)'
        elif better or worse:
            v = f'mixed ({better} better, {worse} worse, {n - better - worse} n.s.)'
        else:
            v = 'n.s.'
        return pd.Series({'dm_sig_better': better, 'dm_sig_worse': worse, 'dm_verdict': v})
    return dm.groupby('model').apply(_summ, include_groups=False).reset_index()


def write_markdown(path: Path, check, tests, pooled, meta):
    fmt = '.4f'
    L = ['# R2: reconciliation study rescored with the exact-metric WRMSSE test', '',
         f'Source forecasts: `{meta["root"]}/seed_{{{",".join(map(str, meta["seeds"]))}}}'
         '/forecasts/` (read-only). Regenerate: '
         f'`python scripts/rescore_reconciliation_r2.py --n-boot {meta["n_boot"]}`.', '',
         'Scoring matches `scripts/run_reconciliation_study.py`: origin O3 '
         f'(test {meta["window"]}, {meta["n_days"]} scored days), WRMSSE scales and '
         'dollar weights from the bottom-level training history before the validation '
         'window (`trb`), all 12 levels over the full 3,049-series bottom level. '
         'delta = WRMSSE(method) - WRMSSE(posthoc_bu); negative = better than '
         'bottom-up (no reconciliation).', '']
    if meta.get('changed') is not None:
        L += ['## Headline', '',
              'Verdicts that change under the exact-metric test (old bottom-level DM '
              '-> exact WRMSSE):', '']
        L += [f'- `{m}`: {old} -> **{new}**' for m, old, new in meta['changed']] or \
             ['- none']
        L += ['']
    L += ['## Recomputation check', '',
         f'Recomputed seed-mean WRMSSE vs `multiseed_leaderboard.csv` (means of '
         f'5-dp-rounded per-seed values). Max |diff| = {meta["max_diff"]:.1e} '
         f'(tolerance 1e-4): **{"PASS" if meta["max_diff"] <= 1e-4 else "FAIL"}**.', '',
         check.to_markdown(index=False, floatfmt='.6f'), '',
         '## Verdicts: exact-metric test vs the old bottom-level DM test', '',
         'Exact-metric verdict: seed-mean bootstrap (the seed-averaged delta, all seeds '
         'resampled on the same 7-day blocks of the shared test window), Holm-adjusted '
         'over the methods; the count is how many seeds are individually significant '
         'in that direction. Old DM: `multiseed_dm_vs_bu.csv` (bottom-level squared '
         'errors only, flattened over series). With 3 seeds the across-seed sign test '
         'cannot go below p = 0.25 and Wilcoxon needs n >= 6, so the seed-pooled '
         'columns are descriptive.', '',
         pooled.to_markdown(index=False, floatfmt=fmt), '',
         '## Per-seed exact-metric tests', '',
         f'wrmsse_delta_test: circular 7-day block bootstrap, {meta["n_boot"]} '
         'resamples; 95% percentile CI; two-sided p (floor 2/(n_boot+1)).', '',
         tests.to_markdown(index=False, floatfmt=fmt), '']
    if meta.get('notes'):
        L += ['## Notes', ''] + [f'- {n}' for n in meta['notes']] + ['']
    path.write_text('\n'.join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', default=str(main_checkout_root() / 'artifacts' / 'G15_study'))
    ap.add_argument('--out', default=str(REPO_ROOT / 'artifacts' / 'G15_study'
                                         / 'r2_significance.md'))
    ap.add_argument('--seeds', default='42,1,7')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--boot-seed', type=int, default=0)
    ap.add_argument('--features', default=None)
    ap.add_argument('--proc-dir', default=str(REPO_ROOT / 'data' / 'processed'))
    ap.add_argument('--horizon', type=int, default=28)
    ap.add_argument('--tol', type=float, default=1e-4)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')

    root, out = Path(args.root), Path(args.out)
    seeds = [int(s) for s in args.seeds.split(',')]
    fcs = load_forecasts(root, seeds)
    S, order, levels = load_hierarchy(args.proc_dir)
    frames = origin_frames(load_features(resolve_features(args.features)),
                           args.horizon, ORIGIN)
    scores, tests, pooled = rescore(fcs, frames, S, order, levels,
                                    n_boot=args.n_boot, boot_seed=args.boot_seed)

    # recomputation check against the committed leaderboard
    mean = scores.groupby('model')['wrmsse'].mean().rename('recomputed_mean')
    lb_path = root / 'multiseed_leaderboard.csv'
    if lb_path.exists():
        lb = pd.read_csv(lb_path).set_index('model')['mean'].rename('leaderboard_mean')
        check = pd.concat([lb, mean], axis=1)
    else:
        log.warning(f'{lb_path} missing: no leaderboard check')
        check = mean.to_frame().assign(leaderboard_mean=np.nan)
    check['abs_diff'] = (check['recomputed_mean'] - check['leaderboard_mean']).abs()
    check = check.sort_values('recomputed_mean').reset_index(names='model')
    max_diff = float(check['abs_diff'].max())
    log.info(f'leaderboard check: max |diff| = {max_diff:.2e}')

    dm = old_dm_summary(root / 'multiseed_dm_vs_bu.csv')
    if dm is not None:
        pooled = pooled.merge(dm, on='model', how='left')
    pooled = pooled.sort_values('mean_delta').reset_index(drop=True)
    tests = tests.sort_values(['model', 'seed']).reset_index(drop=True)

    notes = []
    for a, b in [('trainable_wrmsse', 'trainable_levelwise_wls')]:
        if all(a in fcs[s] and b in fcs[s] for s in seeds):
            diffs = []
            for s in seeds:
                m = fcs[s][a].merge(fcs[s][b], on=['series_id', 'date'])
                if len(m) == len(fcs[s][a]):
                    diffs.append(float((m['point_forecast_x'] - m['point_forecast_y'])
                                       .abs().max()))
            if len(diffs) == len(seeds) and max(diffs) < 1e-3:
                notes.append(f'`{a}` and `{b}` produced numerically near-identical '
                             f'forecasts for every seed (max |diff| {max(diffs):.1e} '
                             'per series-day), so their rows agree to 4 dp: count them '
                             'as one method when correcting for multiplicity.')
    changed = None
    if 'dm_verdict' in pooled:
        changed = [(r.model, r.dm_verdict, r.verdict) for r in pooled.itertuples()
                   if isinstance(r.dm_verdict, str)
                   and r.dm_verdict.split()[0] != r.verdict.split()[0]]
    sd = sorted(fcs[seeds[0]][BASELINE]['date'].unique())
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(out, check, tests, pooled,
                   {'root': _label(root), 'seeds': seeds, 'n_boot': args.n_boot,
                    'max_diff': max_diff, 'n_days': len(sd), 'notes': notes,
                    'changed': changed,
                    'window': f'{pd.Timestamp(sd[0]).date()}..{pd.Timestamp(sd[-1]).date()}'})
    tests.merge(pooled[['model', 'verdict']], on='model').to_csv(
        out.with_suffix('.csv'), index=False)
    log.info(f'wrote {out}')
    with pd.option_context('display.width', 220, 'display.max_columns', 30):
        print(check.to_string(index=False))
        print(pooled.to_string(index=False))
    if max_diff > args.tol:
        log.error(f'recomputed means differ from the leaderboard by {max_diff:.2e} '
                  f'> {args.tol}')
        return 1
    return 0


def _label(p: Path) -> str:
    try:
        return str(p.relative_to(main_checkout_root()))
    except ValueError:
        return str(p)


if __name__ == '__main__':
    sys.exit(main())
