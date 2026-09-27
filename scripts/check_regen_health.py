#!/usr/bin/env python
"""Post-run sanity check on one regenerated seed directory.

The failure this exists to catch is not a crash. It is a variant that writes a
forecast file full of NaN, which the accumulation step globs back in, WRMSSE
scores as a blank, and the results table then carries as an ordinary-looking
row. Four of ten variants reached the table that way in the first regeneration
attempt.

Checks, per seed directory:
  * every expected variant produced a forecast file
  * no forecast file is NaN anywhere in point_forecast
  * every artefact carries a provenance manifest and all manifests agree on
    one git SHA -- which is what "one code state" means here. Config hashes
    legitimately differ between variants, since each manifest records its own
    `recon_method`, so they are reported but not failed on.
  * the results table exists and lists every variant

Exit status is non-zero if any check fails, so the runner surfaces it.
"""
import json
import sys
from pathlib import Path

import pandas as pd

EXPECTED = [
    'mamba_global', 'mamba_feat',
    'mamba_recon_diff_mint_log', 'mamba_recon_wrmsse', 'mamba_recon_levelwise',
    'mamba_recon_projection_ols', 'mamba_recon_erm', 'mamba_recon_levelwise_wls',
    'mamba_recon_sharq_inspired',
    'mamba_recon_feat_wrmsse', 'mamba_recon_feat_levelwise',
    'mamba_recon_feat_sharq_inspired',
]


def main(seed_dir: Path) -> int:
    print(f'\n── regeneration health check: {seed_dir} ' + '─' * 24)
    problems, shas, hashes = [], set(), set()

    for variant in EXPECTED:
        fc = seed_dir / f'{variant}_forecasts.csv'
        if not fc.exists():
            problems.append(f'{variant}: no forecast file')
            continue

        df = pd.read_csv(fc)
        if 'point_forecast' not in df.columns:
            problems.append(f'{variant}: no point_forecast column')
            continue
        col = df['point_forecast']
        n_nan = int(col.isna().sum())
        if n_nan:
            problems.append(f'{variant}: {n_nan:,}/{len(df):,} NaN forecasts '
                            f'({n_nan / len(df):.1%})')
            continue

        man = fc.with_suffix('.csv.manifest.json')
        if not man.exists():
            problems.append(f'{variant}: no provenance manifest')
        else:
            m = json.loads(man.read_text())
            shas.add(m.get('git_sha'))
            hashes.add(m.get('config_hash'))

        print(f'  {variant:36s} rows={len(df):>7,}  mean={col.mean():8.4f}  OK')

    if len(shas) > 1:
        problems.append(f'manifests span {len(shas)} git SHAs: {sorted(shas)} — '
                        'the table would mix code states, which is the failure '
                        'this regeneration exists to remove')

    results = seed_dir / 'mamba_ablation_results.csv'
    if not results.exists():
        problems.append('mamba_ablation_results.csv missing — scoring pass did not run')
    else:
        got = set(pd.read_csv(results)['model'])
        missing = [v for v in EXPECTED if v not in got]
        if missing:
            problems.append(f'results table missing rows: {missing}')

    print('─' * 78)
    if problems:
        print(f'FAILED — {len(problems)} problem(s):')
        for p in problems:
            print(f'  ✗ {p}')
        return 1
    print(f'PASSED — {len(EXPECTED)} variants, one git SHA ({shas.pop()[:9]}), '
          f'{len(hashes)} per-variant config hashes, no NaN.')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: check_regen_health.py <artifacts/regen/seed_N>')
    sys.exit(main(Path(sys.argv[1])))
