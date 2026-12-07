"""scripts/aggregate_electricity_stride.py on synthetic electricity runs.

The fixture writes runs exactly as scripts/train_electricity.py does: the
per-issue-hour table and the summary aggregates come from its own
issue_hour_eval(), on a synthetic hourly panel cached where
m5_baselines/data/electricity.py looks for it.
"""
import importlib.util
import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m5_baselines.data import electricity as E
from m5_baselines.models.ssm_base import SEQ_LEN
from m5_baselines.phase_lock import trained_phases

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location(
    'aggregate_electricity_stride', ROOT / 'scripts' / 'aggregate_electricity_stride.py')
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)

N_CLIENTS = 4


def _wide():
    idx = pd.date_range(E.START, E.END, freq='h', name='date')
    rng = np.random.default_rng(0)
    return pd.DataFrame({f'MT_{i:03d}': (10 + 3 * i) * (2 + np.sin(2 * np.pi * idx.hour / 24))
                         + rng.uniform(0, 1, len(idx)) for i in range(1, N_CLIENTS + 1)},
                        index=idx)


def _err_sd(stride, cov, trained):
    """Synthetic error level: untrained phases are worse, covariates halve that."""
    if trained:
        return 0.04
    return 0.15 if cov else 0.3


def _write_run(run_dir: Path, long, model, origin, cell, seed, summary_overrides=None):
    import train_electricity as TE
    stride, cov = int(cell[1:].split('_')[0]), cell.endswith('_cov')
    tr, va, te, sp = E.split_electricity(long, origin, E.HORIZON)
    actuals = pd.concat([tr, va, te])[['id', 'date', 'sales']]
    test_start_t = int(te.loc[te['date'] == sp.test_day[0], 't'].iloc[0])
    tp = set(trained_phases(stride, E.PERIOD, SEQ_LEN))
    rng = np.random.default_rng(seed * 1000 + stride * 10 + cov)
    a = actuals.set_index(['id', 'date'])['sales']
    rows = []
    for h, tau in enumerate(sp.issue_times):
        trained = (test_start_t + h) % E.PERIOD in tp
        dates = pd.date_range(tau, periods=E.HORIZON, freq='h')
        for c in sorted(long['id'].unique()):
            # one multiplicative bias per (client, issue hour): the daily shape
            # is exact, so every fingerprint finds shift 0
            b = rng.normal(0, _err_sd(stride, cov, trained))
            y = a.loc[c].reindex(dates).to_numpy()
            rows.append(pd.DataFrame({'series_id': c, 'issue_time': tau, 'date': dates,
                                      'step': np.arange(E.HORIZON),
                                      'point_forecast': y * (1 + b)}))
    preds = pd.concat(rows, ignore_index=True)
    table, ag = TE.issue_hour_eval(tr, actuals, preds, stride, test_start_t)
    run_dir.mkdir(parents=True)
    preds.to_csv(run_dir / f'{model}_forecasts.csv', index=False)
    table.to_csv(run_dir / 'issue_hours.csv', index=False)
    s = {'dataset': 'electricity', 'period': 24, 'model': model, 'seed': seed,
         'stride': stride, **{k: TE._r(v) for k, v in ag.items()},
         'git_sha': 'abc123def4567890', 'future_covariates': cov, 'origin': origin,
         'epochs': 10, 'epochs_run': 10, 'best_epoch': 9, 'n_series': N_CLIENTS,
         'train_minutes': 0.5, 'clients': sorted(long['id'].unique())}
    s.update(summary_overrides or {})
    (run_dir / 'stage1_summary.json').write_text(json.dumps(s))
    return s


MLP_CELLS = ['s24_nocov', 's24_cov', 's25_nocov', 's25_cov', 's23_cov', 's12_nocov']


@pytest.fixture(scope='module')
def study(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('elec')
    proc = tmp / 'proc'
    proc.mkdir()
    _wide().to_parquet(proc / E.CACHE_NAME)
    long = E.load_electricity(n_clients=N_CLIENTS, raw_dir=tmp / 'raw', processed_dir=proc)
    root = tmp / 'stride' / 'electricity'
    for seed in (42, 1):
        for cell in MLP_CELLS:
            _write_run(root / 'mlp_global' / 'O1' / cell / f'seed_{seed}', long,
                       'mlp_global', 'O1', cell, seed)
    _write_run(root / 'mlp_global' / 'O2' / 's24_cov' / 'seed_42', long, 'mlp_global',
               'O2', 's24_cov', 42)
    (root / 'mlp_global' / 'O2' / 's25_cov' / 'seed_42').mkdir(parents=True)  # in progress
    for cell in ('s24_cov', 's25_cov'):
        _write_run(root / 'mamba_global' / 'O1' / cell / 'seed_42', long, 'mamba_global',
                   'O1', cell, 42)
    return {'tmp': tmp, 'proc': proc, 'root': root, 'long': long}


def _run(study, out, *extra):
    argv = ['--root', str(study['root']), '--out', str(out), '--n-boot', '200',
            '--raw-dir', str(study['tmp'] / 'raw'), '--processed-dir', str(study['proc']),
            *extra]
    assert agg.main(argv) == 0
    names = ('runs', 'cells', 'dose_response', 'trained_untrained', 'shift_match',
             'paired_effects', 'pooled_effects')
    return {n: pd.read_csv(out / f'{n}.csv') for n in names}


@pytest.fixture(scope='module')
def res(study):
    out = study['tmp'] / 'out'
    return _run(study, out), out


class TestDiscovery:
    def test_parse_run_dir(self):
        assert agg._parse_run_dir(('lstm_global', 'O1', 's24_cov', 'seed_7')) == \
            ('lstm_global', 'O1', 's24_cov', 7)
        assert agg._parse_run_dir(('O1', 's24_cov', 'seed_7')) is None
        assert agg._parse_run_dir(('m', 'O1', 's24', 'seed_7')) is None
        assert agg._parse_run_dir(('_old', 'O1', 's24_cov', 'seed_7')) is None

    def test_partial_runs_tolerated(self, study):
        runs = agg.discover_runs(study['root'])
        assert len(runs) == 2 * len(MLP_CELLS) + 1 + 2
        assert (runs['g'] == runs['stride'].map(lambda s: gcd(s, 24))).all()
        assert agg.discover_runs(study['tmp'] / 'missing').empty

    def test_label_mismatch_is_loud(self, study, tmp_path):
        _write_run(tmp_path / 'mlp_global' / 'O1' / 's24_cov' / 'seed_1', study['long'],
                   'mlp_global', 'O1', 's24_cov', 1, summary_overrides={'stride': 25})
        with pytest.raises(ValueError, match='path says'):
            agg.discover_runs(tmp_path)


class TestTables:
    def test_recomputed_per_client_rmsse_matches_summaries(self, res):
        runs = res[0]['runs']
        assert runs['mean_rmsse_recomputed'].notna().all()
        assert runs['abs_diff'].max() <= 1e-6

    def test_cells(self, res):
        c = res[0]['cells']
        row = c[(c['model'] == 'mlp_global') & (c['cell'] == 's24_cov')
                & (c['origin'] == 'O1')].iloc[0]
        assert row['n_seeds'] == 2 and row['seeds'] == '1,42' and row['mean_rmsse_std'] > 0
        one = c[(c['model'] == 'mlp_global') & (c['origin'] == 'O2')].iloc[0]
        assert one['n_seeds'] == 1 and np.isnan(one['mean_rmsse_std'])

    def test_dose_response(self, res):
        d = res[0]['dose_response']
        m = d[(d['model'] == 'mlp_global') & (d['cov'] == True)]       # noqa: E712
        assert list(m['g']) == [24, 1, 1]                               # descending g
        assert set(m[m['g'] == 1]['stride']) == {25, 23}
        assert m['phase_coverage'].tolist() == pytest.approx([1 / 24, 1, 1])
        assert m[m['g'] == 1]['rel_to_coprime'].mean() == pytest.approx(1.0)
        assert m[m['g'] == 24]['rel_to_coprime'].iloc[0] > 1           # locked is worse
        s24 = m[m['g'] == 24].iloc[0]
        assert s24['n_runs'] == 3                                       # O1 x 2 + O2 x 1
        nocov = d[(d['model'] == 'mlp_global') & (d['cov'] == False)]  # noqa: E712
        assert list(nocov['g']) == [24, 12, 1]

    def test_trained_untrained(self, res):
        t = res[0]['trained_untrained'].set_index(['model', 'cell'])
        s24 = t.loc[('mlp_global', 's24_nocov')]
        assert s24['n_trained_issue_hours'] == 1 and s24['rmsse_gap'] > 0
        s25 = t.loc[('mlp_global', 's25_nocov')]
        assert s25['n_trained_issue_hours'] == 24 and np.isnan(s25['rmsse_untrained'])
        assert t.loc[('mlp_global', 's12_nocov'), 'n_trained_issue_hours'] == 2

    def test_shift_match(self, res):
        s = res[0]['shift_match'].set_index(['model', 'cell'])
        # forecasts keep the exact daily shape: best shift 0 everywhere, which
        # is the prediction on trained hours and not on untrained ones
        assert s.loc[('mlp_global', 's25_cov'), 'match_all'] == 1.0
        assert s.loc[('mlp_global', 's24_cov'), 'match_trained'] == 1.0
        assert s.loc[('mlp_global', 's24_cov'), 'match_untrained'] == 0.0
        assert s.loc[('mlp_global', 's24_cov'), 'match_all'] == pytest.approx(1 / 24, abs=1e-6)  # summary: 6 dp


class TestPairedEffects:
    def test_which_contrasts(self, res):
        eff = res[0]['paired_effects']
        mlp = eff[eff['model'] == 'mlp_global']
        assert set(zip(mlp['origin'], mlp['seed'])) == {('O1', 42), ('O1', 1)}  # O2 partial
        assert set(mlp['effect']) == {'locked_vs_s25_nocov', 'locked_vs_s25_cov',
                                      'locked_vs_s23_cov', 'cov_at_s24', 'cov_at_s25'}
        assert len(mlp) == 10
        mb = eff[eff['model'] == 'mamba_global']
        assert mb['effect'].tolist() == ['locked_vs_s25_cov']

    def test_deltas_and_cis(self, res):
        eff = res[0]['paired_effects']
        for _, r in eff.iterrows():
            # the client bootstrap's point estimate IS the reported metric delta
            assert r['delta'] == pytest.approx(r['delta_summary'], abs=2e-6)
            assert r['ci_low'] <= r['delta'] <= r['ci_high']
            assert r['n_clients'] == N_CLIENTS and r['n_hours'] == 24
        by = eff[eff['model'] == 'mlp_global'].groupby('effect')['delta'].mean()
        assert by['locked_vs_s25_nocov'] > 0 and by['locked_vs_s25_cov'] > 0
        assert by['cov_at_s24'] < 0                        # covariates help the locked stride
        s24 = eff[(eff['effect'] == 'locked_vs_s25_nocov')]
        assert (s24['n_hours_first_better'] <= 6).all()    # s24 loses most issue hours

    def test_pooled(self, res):
        p = res[0]['pooled_effects']
        m = p[p['model'] == 'mlp_global'].set_index('effect')
        assert (m['n_pairs'] == 2).all()
        assert list(m.index) == [e[0] for e in agg.EFFECTS if e[0] in m.index]  # design order
        assert m.loc['locked_vs_s25_nocov', 'n_negative'] == 0

    def test_markdown(self, res):
        md = (res[1] / 'electricity_stride.md').read_text()
        for sec in ('## (a)', '## (b)', '## (c)', '## (d)', '## (e)', '## (f)'):
            assert sec in md
        assert 'cluster bootstrap over clients' in md and 'No bootstrap' not in md


def test_no_data_still_reports_deltas(study, tmp_path):
    r = _run(study, tmp_path / 'o', '--no-data')
    eff = r['paired_effects']
    assert len(eff) == 11 and eff['ci_low'].isna().all()
    assert (eff['delta'] == eff['delta_summary']).all()
    assert 'No bootstrap' in (tmp_path / 'o' / 'electricity_stride.md').read_text()


def test_missing_data_falls_back(study, tmp_path):
    argv = ['--root', str(study['root']), '--out', str(tmp_path / 'o'), '--n-boot', '10',
            '--raw-dir', str(tmp_path / 'raw'), '--processed-dir', str(tmp_path / 'proc')]
    assert agg.main(argv) == 0
    eff = pd.read_csv(tmp_path / 'o' / 'paired_effects.csv')
    assert eff['ci_low'].isna().all() and len(eff) == 11


def test_summary_mismatch_fails(study, tmp_path):
    root = tmp_path / 'r'
    _write_run(root / 'mlp_global' / 'O1' / 's24_cov' / 'seed_1', study['long'],
               'mlp_global', 'O1', 's24_cov', 1, summary_overrides={'mean_rmsse': 9.0})
    with pytest.raises(AssertionError, match='recomputed mean_rmsse'):
        agg.main(['--root', str(root), '--out', str(tmp_path / 'o'), '--n-boot', '10',
                  '--raw-dir', str(study['tmp'] / 'raw'),
                  '--processed-dir', str(study['proc'])])


def test_empty_root_returns_1(tmp_path):
    assert agg.main(['--root', str(tmp_path / 'none'), '--out', str(tmp_path / 'o'),
                     '--no-data']) == 1


class TestPairedBootstrap:
    def test_point_estimate_is_mean_difference(self):
        a = pd.Series([1.0, 2.0, 3.0, 4.0], index=list('abcd'))
        b = pd.Series([0.5, 2.5, 2.0, 3.0], index=list('abcd'))
        t = agg.paired_bootstrap(a, b, n_boot=500)
        assert t['delta'] == pytest.approx((a - b).mean())
        assert t['ci_low'] <= t['delta'] <= t['ci_high'] and t['n_clients'] == 4

    def test_identical_runs(self):
        a = pd.Series([1.0, 2.0, 3.0], index=list('abc'))
        t = agg.paired_bootstrap(a, a.copy(), n_boot=100)
        assert t['delta'] == 0 and t['p_value'] == 1.0

    def test_consistent_sign_is_significant(self):
        rng = np.random.default_rng(0)
        b = pd.Series(rng.uniform(1, 2, 50), index=[f'c{i}' for i in range(50)])
        t = agg.paired_bootstrap(b + 0.3 + rng.normal(0, 0.01, 50), b, n_boot=999)
        assert t['p_value'] < 0.01 and t['ci_low'] > 0

    def test_needs_the_same_clients(self):
        with pytest.raises(ValueError, match='same clients'):
            agg.paired_bootstrap(pd.Series([1.0], index=['a']),
                                 pd.Series([1.0], index=['b']))
