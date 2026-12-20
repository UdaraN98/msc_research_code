"""Seed-mean RMSSE by distinct hierarchy level at O1 and O2 (CA_1), read from
the saved run summaries (stage1_summary.json / summary.json).  Trains nothing.

    uv run python paper_secondary/analysis/level_means.py
Writes paper_secondary/derived/level_means_O1_O2.csv.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = {42, 1, 7}
rows = []
paths = {
    'mamba_global': ROOT / 'artifacts/stride/{o}/s5_cov',
    's4_global': ROOT / 'artifacts/stride/s4_global/{o}/s5_cov',
    'lstm_global': ROOT / 'artifacts/stride/lstm_global/{o}/s5_cov',
    'mlp_global': ROOT / 'artifacts/stride/mlp_global/{o}/s5_cov',
    'lightgbm': ROOT / 'artifacts/baselines/lightgbm/{o}',
    'ets_mint': ROOT / 'artifacts/baselines/ets_mint/{o}',
    'clustered_lstm': ROOT / 'artifacts/baselines/clustered_lstm/{o}',
    'nbeats': ROOT / 'artifacts/baselines/nbeats/{o}',
}
for model, tpl in paths.items():
    for o in ('O1', 'O2'):
        for sd in sorted(Path(str(tpl).format(o=o)).glob('seed_*')):
            seed = int(sd.name.split('_')[1])
            if seed not in SEEDS:
                continue
            f = sd / 'stage1_summary.json'
            f = f if f.exists() else sd / 'summary.json'
            s = json.loads(f.read_text())
            pl = s['per_level']
            rows.append({'model': model, 'origin': o, 'seed': seed, 'wrmsse': s['wrmsse'],
                         'total': pl['Level_1'], 'category': pl['Level_4'],
                         'department': pl['Level_5'], 'item': pl['Level_10'],
                         'holdout_val': s.get('holdout_val'), 'epochs': s.get('epochs')})
df = pd.DataFrame(rows)
g = df.groupby(['model', 'origin']).agg(n=('seed', 'count'), wrmsse=('wrmsse', 'mean'),
                                        wrmsse_sd=('wrmsse', 'std'), total=('total', 'mean'),
                                        category=('category', 'mean'),
                                        department=('department', 'mean'),
                                        item=('item', 'mean')).reset_index()
out = ROOT / 'paper_secondary/derived'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'level_runs_O1_O2.csv', index=False)
g.to_csv(out / 'level_means_O1_O2.csv', index=False)
pd.set_option('display.width', 200)
print(g.round(4).to_string())
