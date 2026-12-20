"""Every sequence-model family (stride 5 + calendar covariates) against each
baseline, on the development windows O1 and O2 of store CA_1.

Reads saved forecasts only; trains nothing.  Reuses the scoring and the
exact-metric bootstrap of scripts/aggregate_stride_study.py, which produced
artifacts/stride_study/vs_baselines.csv for Mamba alone.  This script extends
the same comparison to S4D, the LSTM and the MLP (same framework, seeds 42, 1
and 7, paired with the baseline run of the same seed; ETS is deterministic and
pairs with every seed).

    uv run python paper_secondary/analysis/families_vs_baselines.py

Writes paper_secondary/derived/families_vs_baselines{,_pooled}.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import aggregate_stride_study as ass  # noqa: E402
from m5_baselines.evaluation.significance import (paired_delta_summary,  # noqa: E402
                                                  wrmsse_delta_test)
from m5_baselines.evaluation.study_io import (load_features, load_hierarchy,  # noqa: E402
                                              resolve_features)

FAMILIES = ['mamba_global', 's4_global', 'lstm_global', 'mlp_global']
SEEDS = [42, 1, 7]
OUT = ROOT / 'paper_secondary' / 'derived'


def main():
    runs = ass.discover_runs(ROOT / 'artifacts' / 'stride')
    runs = runs[(runs['batch'] == 'current') & runs['model'].isin(FAMILIES)
                & (runs['cell'] == 's5_cov') & runs['seed'].isin(SEEDS)
                & runs['origin'].isin(['O1', 'O2'])]
    base = ass.discover_baselines(ROOT / 'artifacts' / 'baselines')
    allr = pd.concat([runs.assign(deterministic=False), base], ignore_index=True)

    S, order, levels = load_hierarchy(str(ROOT / 'data' / 'processed'))
    feats = load_features(resolve_features(None))
    cache = ass.OriginCache(feats, S, order, levels, 28)
    allr, Qs = ass.score_runs(allr, cache, tol=1e-6)
    print('runs scored:', len(Qs), 'max |diff| vs summaries:', allr['abs_diff'].max())

    fam = allr[allr['model'].isin(FAMILIES)]
    bl = allr[allr['cell'] == ass.BASELINE_CELL]
    rows = []
    for bi, b in bl.iterrows():
        det = bool(b.get('deterministic')) if not pd.isna(b.get('deterministic')) else False
        for fi, f in fam[fam['origin'] == b['origin']].iterrows():
            if not det and f['seed'] != b['seed']:
                continue
            t = wrmsse_delta_test(cache.get(b['origin'])['parts'], Qs[fi], Qs[bi],
                                  n_boot=2000, seed=0)
            rows.append({'family': f['model'], 'baseline': b['model'], 'origin': b['origin'],
                         'seed': int(f['seed']), 'family_wrmsse': float(f['wrmsse']),
                         'baseline_wrmsse': float(b['wrmsse']), 'delta': t['delta'],
                         'ci_low': t['ci_low'], 'ci_high': t['ci_high'],
                         'p_value': t['p_value']})
    vs = pd.DataFrame(rows).sort_values(['family', 'baseline', 'origin', 'seed'])
    OUT.mkdir(parents=True, exist_ok=True)
    vs.to_csv(OUT / 'families_vs_baselines.csv', index=False)

    pooled = []
    for (fm, bln), g in vs.groupby(['family', 'baseline']):
        s = paired_delta_summary(g['delta'].tolist())
        sig = g['p_value'] < 0.05
        per_origin = {o: (float(gg['family_wrmsse'].mean()), float(gg['baseline_wrmsse'].mean()))
                      for o, gg in g.groupby('origin')}
        pooled.append({'family': fm, 'baseline': bln, 'n_pairs': s['n'],
                       'family_O1': per_origin['O1'][0], 'baseline_O1': per_origin['O1'][1],
                       'family_O2': per_origin['O2'][0], 'baseline_O2': per_origin['O2'][1],
                       'mean_delta': s['mean_delta'],
                       'min_delta': float(g['delta'].min()), 'max_delta': float(g['delta'].max()),
                       'n_family_better': s['n_model1_better'],
                       'n_sig_family_better': int((sig & (g['delta'] < 0)).sum()),
                       'n_sig_baseline_better': int((sig & (g['delta'] > 0)).sum()),
                       'sign_p': s['sign_p'], 'wilcoxon_p': s['wilcoxon_p']})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(OUT / 'families_vs_baselines_pooled.csv', index=False)
    pd.set_option('display.width', 250)
    print(pooled.round(4).to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
