"""
Summary of the series-embedding ablation (PRESPEC addendum, P7).

Reads artifacts/embedding_ablation/<model>/<origin>/<cell>/seed_<s>/stage1_summary.json
and the no-embedding CA_1 cells from the stride study, and writes
artifacts/stride_study/embedding_ablation.md.

P7 (pre-specified): with a learned series embedding and no covariates, the
random-offset cell s7r no longer matches the coprime stride s5, so phase diversity
alone stops being a remedy once the model can identify the series.

  python scripts/embedding_summary.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirmatory_check import load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ('mlp_global', 'lstm_global')
BASE_ROOTS = [ROOT / 'artifacts/stride', ROOT / 'artifacts/stride_cuda',
              ROOT / 'artifacts/review_runs/runs']


def main():
    e = load([ROOT / 'artifacts/embedding_ablation'])
    b = load([r for r in BASE_ROOTS if r.exists()])
    b = b[(b['dataset'] == 'm5') & (b['store'] == 'CA_1') & b['model'].isin(MODELS)
          & b['origin'].isin(['O1', 'O2']) & b['seed'].isin(sorted(e['seed'].unique()))]
    e = e.assign(emb='yes', cell=e['cell'].str.replace('_emb', '', regex=False))
    b = b.assign(emb='no')
    d = pd.concat([e, b], ignore_index=True)
    d = d[d['cell'].isin([f'{c}_{v}' for c in ('s7', 's7r', 's5') for v in ('nocov', 'cov')])]

    m = (d.groupby(['model', 'emb', 'cell'])['err'].agg(['mean', 'std', 'count'])
         .round(3).reset_index())
    lines = ['# Series-embedding ablation (CA_1, O1+O2, seeds '
             + ', '.join(map(str, sorted(e['seed'].unique()))) + ')', '',
             'WRMSSE, mean over seeds x windows. `emb=yes` runs: '
             'artifacts/embedding_ablation (code SHA in each manifest).', '',
             m.to_markdown(index=False), '']

    rows = []
    for (mod, emb, v), g in d.assign(v=d['cell'].str.split('_').str[1]).groupby(
            ['model', 'emb', 'v']):
        piv = g.pivot_table(index=['origin', 'seed'], columns=g['cell'].str.split('_').str[0],
                            values='err')
        if not {'s7r', 's5'} <= set(piv.columns):
            continue
        gap = (piv['s7r'] - piv['s5']).dropna()
        rows.append({'model': mod, 'covariates': v, 'embedding': emb, 'n': len(gap),
                     'gap s7r - s5 (mean)': round(gap.mean(), 3),
                     'min': round(gap.min(), 3), 'max': round(gap.max(), 3)})
    lines += ['## Gap between random-offset stride 7 and coprime stride 5', '',
              'P7 predicts a positive gap without covariates once the embedding is on.', '',
              pd.DataFrame(rows).to_markdown(index=False), '']

    sh = e[e['cell'].str.endswith('nocov')].groupby(['model', 'cell'])['shift_ok'].mean()
    lines += ['## Share of embedding runs with the predicted 2-day shift (no covariates)', '',
              sh.round(2).reset_index().to_markdown(index=False), '']
    out = ROOT / 'artifacts/stride_study/embedding_ablation.md'
    out.write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
