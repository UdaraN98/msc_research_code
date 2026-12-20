"""VERIFICATION ONLY (no new claim): recompute the O3 (d_1914-1941, the M5
public-leaderboard window) Mamba-vs-LightGBM comparison quoted in thesis
Ch. 4 from saved forecasts.  Mamba = G15 posthoc_bu forecasts (seeds 42, 1, 7);
LightGBM = artifacts/lightgbm_forecasts.csv.  Scoring as in
scripts/rescore_reconciliation_r2.py.  Trains nothing.

    uv run python paper_secondary/analysis/verify_o3_parity.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from m5_baselines.evaluation.metrics import (scaled_sq_errors, wrmsse_from_parts,  # noqa
                                             wrmsse_parts)
from m5_baselines.evaluation.significance import (wrmsse_contrast_test,  # noqa
                                                  wrmsse_delta_test)
from m5_baselines.evaluation.study_io import (load_features, load_hierarchy,  # noqa
                                              origin_frames, resolve_features)

S, order, levels = load_hierarchy(str(ROOT / 'data/processed'))
fr = origin_frames(load_features(resolve_features(None)), 28, 'O3')
parts = wrmsse_parts(fr['train_bottom'], fr['test_bottom'], S, order, levels)
rd = lambda p: pd.read_csv(p, usecols=['series_id', 'date', 'point_forecast'],
                           parse_dates=['date'])
Ql = scaled_sq_errors(parts, rd(ROOT / 'artifacts/lightgbm_forecasts.csv'))
rows, Qm = [], {}
for s in (42, 1, 7):
    Qm[s] = scaled_sq_errors(parts, rd(ROOT / f'artifacts/G15_study/seed_{s}/forecasts/posthoc_bu_forecasts.csv'))
    t = wrmsse_delta_test(parts, Qm[s], Ql, n_boot=2000, seed=0)
    rows.append({'comparison': f'mamba_s{s} - lightgbm', 'mamba': wrmsse_from_parts(parts, Qm[s]),
                 'lightgbm': wrmsse_from_parts(parts, Ql), **{k: t[k] for k in
                 ('delta', 'ci_low', 'ci_high', 'p_value')}})
k = 1 / 3
t = wrmsse_contrast_test(parts, [x for s in (42, 1, 7) for x in (Qm[s], Ql)],
                         [c for _ in range(3) for c in (k, -k)], n_boot=2000, seed=0)
rows.append({'comparison': 'seed-mean mamba - lightgbm', **{kk: t.get(kk) for kk in
             ('delta', 'ci_low', 'ci_high', 'p_value')}})
df = pd.DataFrame(rows)
df.to_csv(ROOT / 'paper_secondary/derived/verify_o3_parity.csv', index=False)
print(df.round(4).to_string())
