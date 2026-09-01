"""
Aggregate reconciliation studies across seeds, with significance tests.

Reads artifacts/<study-dir>/seed_*/reconciliation_study.csv and, when the
per-method forecasts are present, runs Diebold-Mariano tests against the
bottom-up baseline — because on a corrected backbone the interesting gaps are
sub-1%, which is well inside the range where DM has previously returned
"not significant" in this project.

Usage:
  uv run python scripts/aggregate_reconciliation_seeds.py \
      --study-dir artifacts/G15_study --seeds 42 1 7
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m5_baselines.evaluation.significance import diebold_mariano_test

BASELINE = 'posthoc_bu'

# NOTE ON SCOPE — read before quoting these p-values.
#
# This test compares BOTTOM-LEVEL forecasts only. WRMSSE is dollar-weighted
# across all 12 levels, 9 of which are aggregates, so the two answer different
# questions and can disagree in direction.
#
# Measured on seed 1, posthoc_bu vs trainable_wrmsse:
#     bottom-level raw MSE   5.8103  vs  5.6521   (trainable marginally better)
#     bottom-level RMSSE     0.7538  vs  0.7516   (trainable marginally better)
#     WRMSSE                 0.4941  vs  0.8636   (bottom-up far better)
#
# The entire WRMSSE gap is aggregate coherence, which this test never sees. So
# a trainable method can come out "significantly better" here while being far
# worse on the reported metric. For post-hoc methods the test is well aligned —
# they modify bottom forecasts directly — but for trainable Stage-2 it is not.
#
# TODO: run DM on per-level scaled errors so it tests the same quantity WRMSSE
# reports.


def _actuals(proc: Path, horizon: int) -> pd.DataFrame:
    f = pd.read_parquet(proc / 'features.parquet', columns=['id', 'date', 'd_int', 'sales'])
    f['date'] = pd.to_datetime(f['date'])
    mx = int(f['d_int'].max())
    return f[f['d_int'].isin(range(mx - horizon + 1, mx + 1))][['id', 'date', 'sales']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study-dir', default='artifacts/G15_study')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 1, 7])
    ap.add_argument('--processed-dir', default='data/processed')
    ap.add_argument('--horizon', type=int, default=28)
    args = ap.parse_args()

    root = Path(args.study_dir)
    frames = []
    for s in args.seeds:
        p = root / f'seed_{s}' / 'reconciliation_study.csv'
        if not p.exists():
            print(f'  (missing: {p})')
            continue
        d = pd.read_csv(p)
        d['seed'] = s
        frames.append(d)
    if not frames:
        print('No seed results found.')
        return

    df = pd.concat(frames, ignore_index=True)
    n_seeds = df['seed'].nunique()

    agg = (df.groupby(['model', 'arm'])['wrmsse']
             .agg(['count', 'mean', 'std'])
             .reset_index()
             .sort_values('mean'))
    agg['std'] = agg['std'].fillna(0.0)
    agg['rel_std_%'] = 100 * agg['std'] / agg['mean'].clip(lower=1e-12)
    agg['unstable'] = np.where(agg['rel_std_%'] > 5, 'yes', '')

    print(f'\n=== Multi-seed reconciliation leaderboard ({n_seeds} seed(s)) ===')
    print(agg.to_string(index=False,
                        formatters={'mean': '{:.5f}'.format, 'std': '{:.5f}'.format,
                                    'rel_std_%': '{:.1f}'.format}))

    # ── significance vs bottom-up, per seed ───────────────────────────────
    proc = Path(args.processed_dir)
    act = _actuals(proc, args.horizon)
    A = act.pivot(index='id', columns='date', values='sales').sort_index()

    dm_rows = []
    for s in args.seeds:
        fdir = root / f'seed_{s}' / 'forecasts'
        base_p = fdir / f'{BASELINE}_forecasts.csv'
        if not base_p.exists():
            continue

        def mat(path):
            d = pd.read_csv(path)
            d['date'] = pd.to_datetime(d['date'])
            d = d[d.series_id.isin(A.index)]
            return (d.pivot(index='series_id', columns='date', values='point_forecast')
                     .reindex(A.index).sort_index())

        base = mat(base_p)
        for fp in sorted(fdir.glob('*_forecasts.csv')):
            name = fp.name.replace('_forecasts.csv', '')
            if name == BASELINE:
                continue
            other = mat(fp)
            common = base.columns.intersection(other.columns)
            # Drop any series missing from the actuals or from either forecast
            # set. A handful of bottom ids have no test rows, and reindexing
            # leaves NaN that propagates through the whole DM statistic.
            av, bv, ov = (A[common].to_numpy(), base[common].to_numpy(),
                          other[common].to_numpy())
            keep = ~(np.isnan(av).any(1) | np.isnan(bv).any(1) | np.isnan(ov).any(1))
            if keep.sum() == 0:
                continue
            stat, pv = diebold_mariano_test(
                av[keep].ravel(), ov[keep].ravel(), bv[keep].ravel(),
            )
            # stat > 0 => first argument (the method) has higher loss => bu better
            dm_rows.append({'seed': s, 'model': name, 'dm_stat': round(stat, 3),
                            'p_value': round(pv, 5),
                            'beats_bu': bool(stat < 0 and pv < 0.05),
                            'verdict': ('better than bu' if stat < 0 else 'worse than bu')
                                       + ('' if pv < 0.05 else ' (n.s.)')})

    if dm_rows:
        dm = pd.DataFrame(dm_rows).sort_values(['seed', 'p_value'])
        print(f'\n=== Diebold-Mariano vs {BASELINE} ===')
        print(dm.to_string(index=False))
        dm.to_csv(root / 'multiseed_dm_vs_bu.csv', index=False)
    else:
        print(f'\n(no per-method forecasts found under {root}/seed_*/forecasts — '
              'DM tests skipped)')

    agg.to_csv(root / 'multiseed_leaderboard.csv', index=False)
    (root / 'multiseed_leaderboard.md').write_text(
        f'# Multi-seed reconciliation leaderboard ({n_seeds} seed(s))\n\n'
        + agg.to_markdown(index=False) + '\n')
    print(f'\nWrote {root}/multiseed_leaderboard.{{csv,md}}')


if __name__ == '__main__':
    main()
