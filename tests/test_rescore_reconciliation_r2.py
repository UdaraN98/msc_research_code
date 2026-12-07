"""scripts/rescore_reconciliation_r2.py on a synthetic G15-style tree."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.evaluation.study_io import origin_frames
from tests import study_fixtures as fx

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    'rescore_reconciliation_r2', ROOT / 'scripts' / 'rescore_reconciliation_r2.py')
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

FEATS = fx.features()
FR = origin_frames(FEATS, fx.HORIZON, 'O3')
METHODS = {'posthoc_bu': 1.0, 'posthoc_close': 1.02, 'trainable_bad': 1.6}


def _tree(tmp_path, seeds=(42, 1), n_days=fx.HORIZON):
    root = tmp_path / 'G15'
    S, order, levels = fx.hierarchy()
    days = FR['days'].test_days[:n_days]
    tb = FR['test_bottom'][FR['test_bottom']['date'].isin(
        FEATS[FEATS['d_int'].isin(days)]['date'].unique())]
    lb, dm = [], []
    for s in seeds:
        d = root / f'seed_{s}' / 'forecasts'
        d.mkdir(parents=True)
        for m, scale in METHODS.items():
            fc = fx.forecast(FEATS, days, scale=scale, noise=0.4, seed=s + len(m))
            fc.to_csv(d / f'{m}_forecasts.csv', index=False)
            w = compute_wrmsse(FR['train_bottom'], tb, fc, S, order, levels)['wrmsse']
            lb.append({'model': m, 'wrmsse': round(w, 5)})
            if m != 'posthoc_bu':
                # the old test's (made-up) verdicts: it calls the bad one "better"
                dm.append({'seed': s, 'model': m, 'dm_stat': -3.0 if m == 'trainable_bad'
                           else 0.5, 'p_value': 0.001 if m == 'trainable_bad' else 0.6})
    lbd = pd.DataFrame(lb).groupby('model')['wrmsse'].agg(['count', 'mean']).reset_index()
    lbd.to_csv(root / 'multiseed_leaderboard.csv', index=False)
    pd.DataFrame(dm).to_csv(root / 'multiseed_dm_vs_bu.csv', index=False)
    return root


def _main(root, tmp_path, proc, *extra):
    out = tmp_path / 'out' / 'r2.md'
    rc = rs.main(['--root', str(root), '--out', str(out), '--seeds', '42,1',
                  '--features', str(proc / 'features.parquet'), '--proc-dir', str(proc),
                  '--n-boot', '200', *extra])
    return rc, out


@pytest.fixture
def proc(tmp_path):
    return fx.write_proc_dir(tmp_path / 'proc', FEATS)


def test_end_to_end(tmp_path, proc):
    root = _tree(tmp_path)
    rc, out = _main(root, tmp_path, proc)
    assert rc == 0
    md = out.read_text()
    assert '**PASS**' in md
    res = pd.read_csv(out.with_suffix('.csv'))
    bad = res[res['model'] == 'trainable_bad']
    assert (bad['delta'] > 0).all() and (bad['p_value'] < 0.05).all()
    assert bad['verdict'].iloc[0].startswith('worse')
    assert 'better (every seed)' in md          # the old DM verdict, shown alongside


def test_truncated_score_window(tmp_path, proc):
    """run_reconciliation_study.py scores 28 - slot_offset days when phase-trimmed."""
    root = _tree(tmp_path, n_days=26)
    rc, out = _main(root, tmp_path, proc)
    assert rc == 0 and '26 scored days' in out.read_text()


def test_score_dates_must_agree_and_be_a_prefix():
    test_dates = sorted(FR['test_bottom']['date'].unique())
    mk = lambda days: fx.forecast(FEATS, days)
    td = FR['days'].test_days
    with pytest.raises(ValueError, match='different dates'):
        rs.score_dates_of({'posthoc_bu': mk(td), 'x': mk(td[:20])}, test_dates)
    with pytest.raises(ValueError, match='prefix'):
        rs.score_dates_of({'posthoc_bu': mk(td[2:])}, test_dates)
    assert len(rs.score_dates_of({'posthoc_bu': mk(td[:25])}, test_dates)) == 25


def test_leaderboard_mismatch_fails(tmp_path, proc):
    root = _tree(tmp_path)
    lb = pd.read_csv(root / 'multiseed_leaderboard.csv')
    lb.loc[lb['model'] == 'posthoc_close', 'mean'] += 0.01
    lb.to_csv(root / 'multiseed_leaderboard.csv', index=False)
    rc, out = _main(root, tmp_path, proc)
    assert rc == 1 and '**FAIL**' in out.read_text()
