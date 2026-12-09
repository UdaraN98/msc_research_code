"""scripts/aggregate_electricity_stride.py --dataset nn5 on synthetic NN5 runs.

The fixture writes runs exactly as scripts/train_nn5.py does: the per-issue-day
table and the summary aggregates come from its own issue_day_eval(), on a
synthetic daily panel cached where m5_baselines/data/nn5.py looks for it.
"""
import importlib.util
import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m5_baselines.data import nn5 as N
from m5_baselines.models.ssm_base import SEQ_LEN
from m5_baselines.phase_lock import trained_phases

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import issue_study as IS  # noqa: E402

spec = importlib.util.spec_from_file_location(
    'aggregate_electricity_stride_nn5', ROOT / 'scripts' / 'aggregate_electricity_stride.py')
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)

N_SERIES = 5


def _wide():
    idx = pd.date_range(N.START, N.END, freq='D', name='date')
    rng = np.random.default_rng(0)
    return pd.DataFrame({f'T{i}': (10 + 3 * i) * (2 + np.sin(2 * np.pi * idx.dayofweek / 7))
                         + rng.uniform(0, 1, len(idx)) for i in range(1, N_SERIES + 1)},
                        index=idx)


def _err_sd(cov, trained):
    """Synthetic error level: untrained phases are worse, covariates halve that."""
    if trained:
        return 0.04
    return 0.15 if cov else 0.3


def _write_run(run_dir: Path, long, model, origin, cell, seed, summary_overrides=None):
    import train_nn5 as TN
    stride, cov = int(cell[1:].split('_')[0]), cell.endswith('_cov')
    tr, va, te, sp = N.split_nn5(long, origin)
    actuals = pd.concat([tr, va, te])[['id', 'date', 'sales']]
    t0 = int(te.loc[te['date'] == sp.issue_times[0], 't'].iloc[0])
    tp = set(trained_phases(stride, N.PERIOD, SEQ_LEN))
    rng = np.random.default_rng(seed * 1000 + stride * 10 + cov)
    a = actuals.set_index(['id', 'date'])['sales']
    rows = []
    for d, tau in enumerate(sp.issue_times):
        trained = (t0 + d) % N.PERIOD in tp
        dates = pd.date_range(tau, periods=N.HORIZON, freq='D')
        for c in sorted(long['id'].unique()):
            b = rng.normal(0, _err_sd(cov, trained))
            y = a.loc[c].reindex(dates).to_numpy()
            rows.append(pd.DataFrame({'series_id': c, 'issue_time': tau, 'date': dates,
                                      'step': np.arange(N.HORIZON),
                                      'point_forecast': y * (1 + b)}))
    preds = pd.concat(rows, ignore_index=True)
    table, ag = TN.issue_day_eval(tr, actuals, preds, stride, t0)
    run_dir.mkdir(parents=True)
    preds.to_csv(run_dir / f'{model}_forecasts.csv', index=False)
    table.to_csv(run_dir / 'issue_days.csv', index=False)
    s = {'dataset': 'nn5', 'period': 7, 'model': model, 'seed': seed,
         'stride': stride, **{k: IS._r(v) for k, v in ag.items()},
         'git_sha': 'abc123def4567890', 'future_covariates': cov, 'origin': origin,
         'epochs': 10, 'epochs_run': 10, 'best_epoch': 9, 'n_series': N_SERIES,
         'train_minutes': 0.5, 'clients': sorted(long['id'].unique())}
    s.update(summary_overrides or {})
    (run_dir / 'stage1_summary.json').write_text(json.dumps(s))
    return s


CELLS = ['s7_nocov', 's7_cov', 's5_nocov', 's5_cov', 's8_cov', 's14_nocov']


@pytest.fixture(scope='module')
def study(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('nn5')
    proc = tmp / 'proc'
    proc.mkdir()
    _wide().to_parquet(proc / N.CACHE_NAME)
    long = N.load_nn5(n_series=N_SERIES, raw_dir=tmp / 'raw', processed_dir=proc)
    root = tmp / 'stride' / 'nn5'
    for seed in (42, 1):
        for cell in CELLS:
            _write_run(root / 'mlp_global' / 'O1' / cell / f'seed_{seed}', long,
                       'mlp_global', 'O1', cell, seed)
    _write_run(root / 'mlp_global' / 'O2' / 's7_cov' / 'seed_42', long, 'mlp_global',
               'O2', 's7_cov', 42)
    (root / 'mlp_global' / 'O2' / 's5_cov' / 'seed_42').mkdir(parents=True)  # in progress
    return {'tmp': tmp, 'proc': proc, 'root': root, 'long': long}


def _run(study, out, *extra):
    argv = ['--dataset', 'nn5', '--root', str(study['root']), '--out', str(out),
            '--n-boot', '200', '--raw-dir', str(study['tmp'] / 'raw'),
            '--processed-dir', str(study['proc']), *extra]
    assert agg.main(argv) == 0
    names = ('runs', 'cells', 'dose_response', 'trained_untrained', 'shift_match',
             'paired_effects', 'pooled_effects')
    return {n: pd.read_csv(out / f'{n}.csv') for n in names}


@pytest.fixture(scope='module')
def res(study):
    out = study['tmp'] / 'out'
    return _run(study, out), out


def test_spec():
    s = agg.SPECS['nn5']
    assert s.period == 7 and s.horizon == 28 and s.unit == 'day'
    assert s.strides == (7, 5, 8, 14) and s.locked == 7 and s.coprime == (5, 8)
    assert [e[0] for e in agg.effects(s)] == [
        'locked_vs_s5_nocov', 'locked_vs_s8_nocov', 'locked_vs_s5_cov', 'locked_vs_s8_cov',
        'cov_at_s7', 'cov_at_s5', 'cov_at_s8', 'cov_at_s14']
    assert agg.EFFECTS == agg.effects(agg.SPECS['electricity'])   # default unchanged


def test_discovery_uses_period_7(study):
    runs = agg.discover_runs(study['root'], agg.SPECS['nn5'])
    assert len(runs) == 2 * len(CELLS) + 1
    assert (runs['g'] == runs['stride'].map(lambda s: gcd(s, 7))).all()
    assert set(runs['n_issue_days']) == {7}


def test_wrong_dataset_is_loud(study):
    with pytest.raises(ValueError, match='not electricity'):
        agg.discover_runs(study['root'])                 # default spec: electricity


def test_tables(res):
    r = res[0]
    assert r['runs']['abs_diff'].max() <= 1e-6         # per-ATM RMSSE reproduced
    d = r['dose_response']
    m = d[(d['model'] == 'mlp_global') & (d['cov'] == False)]   # noqa: E712
    assert list(m['g']) == [7, 7, 1]                    # s7, s14, then s5
    assert m['phase_coverage'].tolist() == pytest.approx([1 / 7, 1 / 7, 1])
    assert (m[m['g'] == 7]['rel_to_coprime'] > 1).all()
    t = r['trained_untrained'].set_index(['model', 'cell'])
    assert t.loc[('mlp_global', 's7_nocov'), 'n_trained_issue_days'] == 1
    assert t.loc[('mlp_global', 's14_nocov'), 'n_trained_issue_days'] == 1
    assert t.loc[('mlp_global', 's5_nocov'), 'n_trained_issue_days'] == 7
    assert t.loc[('mlp_global', 's7_nocov'), 'rmsse_gap'] > 0
    s = r['shift_match'].set_index(['model', 'cell'])
    assert s.loc[('mlp_global', 's5_cov'), 'match_all'] == 1.0
    assert s.loc[('mlp_global', 's7_cov'), 'match_all'] == pytest.approx(1 / 7, abs=1e-6)


def test_paired_effects(res):
    eff = res[0]['paired_effects']
    assert set(eff['effect']) == {'locked_vs_s5_nocov', 'locked_vs_s5_cov',
                                  'locked_vs_s8_cov', 'cov_at_s7', 'cov_at_s5'}
    assert len(eff) == 10                               # 5 contrasts x 2 seeds; O2 partial
    for _, r in eff.iterrows():
        assert r['delta'] == pytest.approx(r['delta_summary'], abs=2e-6)
        assert r['ci_low'] <= r['delta'] <= r['ci_high']
        assert r['n_clients'] == N_SERIES and r['n_days'] == 7
    by = eff.groupby('effect')['delta'].mean()
    assert by['locked_vs_s5_nocov'] > 0 and by['cov_at_s7'] < 0
    assert (eff.loc[eff['effect'] == 'locked_vs_s5_nocov', 'n_days_first_better'] <= 2).all()
    p = res[0]['pooled_effects']
    assert list(p['effect']) == [e[0] for e in agg.effects(agg.SPECS['nn5'])
                                 if e[0] in set(p['effect'])]


def test_markdown(res):
    md = (res[1] / 'nn5_stride.md').read_text()
    assert md.startswith('# NN5 stride study')
    for sec in ('## (a)', '## (c) Dose-response: error vs g = gcd(stride, 7)', '## (f)'):
        assert sec in md
    assert 'cluster bootstrap over ATMs' in md and 'share 27 of 28 target days' in md
    assert '--dataset nn5' in md and 'No bootstrap' not in md


def test_no_data(study, tmp_path):
    r = _run(study, tmp_path / 'o', '--no-data')
    assert r['paired_effects']['ci_low'].isna().all()
    assert 'No bootstrap' in (tmp_path / 'o' / 'nn5_stride.md').read_text()
