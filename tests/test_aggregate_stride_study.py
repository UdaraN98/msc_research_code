"""scripts/aggregate_stride_study.py on a synthetic study tree."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.evaluation.study_io import origin_frames
from m5_baselines.phase_lock import aggregate_totals, phase_fingerprint
from tests import study_fixtures as fx

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    'aggregate_stride_study', ROOT / 'scripts' / 'aggregate_stride_study.py')
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)

CELLS = {'s7_nocov': (7, False), 's7_cov': (7, True),
         's5_nocov': (5, False), 's5_cov': (5, True)}


def _write_run(run_dir: Path, feats, origin, cell, seed, model='mamba_global',
               summary_overrides=None):
    stride, cov = CELLS[cell]
    fr = origin_frames(feats, fx.HORIZON, origin)
    # stride 7 = positional model rotated by the aliasing offset (2 here);
    # covariates help only at stride 5 (scale 1.0 vs 1.15), hurt at stride 7
    rotate = 2 if stride == 7 else 0
    scale = {('s7', True): 1.3, ('s7', False): 1.0, ('s5', True): 1.0,
             ('s5', False): 1.15}[(cell[:2], cov)]
    fc = fx.forecast(feats, fr['days'].test_days, rotate=rotate, scale=scale,
                     noise=0.3, seed=seed + 31 * len(cell))
    S, order, levels = fx.hierarchy()
    r = compute_wrmsse(fr['train_bottom'], fr['test_bottom'], fc, S, order, levels)
    _, a, f = aggregate_totals(fc, fr['test_bottom'])
    fp = phase_fingerprint(a, f, 7)
    run_dir.mkdir(parents=True)
    fc.to_csv(run_dir / f'{model}_forecasts.csv', index=False)
    s = {'seed': seed, 'stride': stride, 'wrmsse': round(r['wrmsse'], 6),
         'per_level': {k: round(v, 6) for k, v in r['per_level'].items()},
         'git_sha': 'abc123def4567890', 'future_covariates': cov, 'epochs': 10,
         'origin': origin, 'epochs_run': 10, 'best_epoch': 7,
         'val_curve': [0.1] * 10, 'corr_shift0': round(fp['corr_shift0'], 4),
         'best_shift': fp['best_shift'], 'train_minutes': 1.0}
    s.update(summary_overrides or {})
    (run_dir / 'stage1_summary.json').write_text(json.dumps(s))
    return s


@pytest.fixture(scope='module')
def study(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('stride')
    feats = fx.features()
    proc = fx.write_proc_dir(tmp / 'proc', feats)
    root = tmp / 'stride'
    for cell in CELLS:
        _write_run(root / 'O1' / cell / 'seed_42', feats, 'O1', cell, 42)
        _write_run(root / 'O2' / cell / 'seed_42', feats, 'O2', cell, 42)
    _write_run(root / 'O1' / 's7_nocov' / 'seed_1', feats, 'O1', 's7_nocov', 1)
    (root / 'O2' / 's7_cov' / 'seed_1').mkdir(parents=True)      # in progress
    (root / 'O2' / 's7_cov' / 'seed_1' / 'run.log').write_text('epoch 3')
    _write_run(root / '_archive_es' / 'O1' / 's7_nocov' / 'seed_42', feats, 'O1',
               's7_nocov', 42)
    _write_run(root / 'lgbm' / 'O1' / 's5_cov' / 'seed_42', feats, 'O1', 's5_cov', 42,
               model='lgbm')
    return {'tmp': tmp, 'feats': feats, 'proc': proc, 'root': root}


def _run(study, out, *extra):
    argv = ['--root', str(study['root']), '--out', str(out),
            '--features', str(study['proc'] / 'features.parquet'),
            '--proc-dir', str(study['proc']), '--n-boot', '60',
            '--baselines-root', '', *extra]
    assert agg.main(argv) == 0
    return {n: pd.read_csv(out / f'{n}.csv') for n in
            ('runs', 'cells', 'paired_effects', 'pooled_effects', 'phase')}


class TestDiscovery:
    def test_parse_run_dir(self):
        assert agg._parse_run_dir(('O1', 's7_cov', 'seed_42')) == \
            ('current', 'mamba_global', 'O1', 's7_cov', 42)
        assert agg._parse_run_dir(('lgbm', 'O2', 's5_nocov', 'seed_7')) == \
            ('current', 'lgbm', 'O2', 's5_nocov', 7)
        assert agg._parse_run_dir(('_archive_x', 'O1', 's7_cov', 'seed_1'))[0] == '_archive_x'
        assert agg._parse_run_dir(('O1', 'weird', 'seed_1')) is None
        assert agg._parse_run_dir(('O1', 's7_cov')) is None

    def test_archive_skipped_and_partial_tolerated(self, study):
        runs = agg.discover_runs(study['root'])
        assert len(runs) == 10                    # 8 + seed_1 + lgbm; no archive
        assert set(runs['batch']) == {'current'}
        assert set(runs['model']) == {'mamba_global', 'lgbm'}
        assert len(agg.discover_runs(study['root'], include_archive=True)) == 11

    def test_label_mismatch_is_loud(self, tmp_path, study):
        _write_run(tmp_path / 'O1' / 's7_cov' / 'seed_42', study['feats'], 'O1',
                   's7_cov', 42, summary_overrides={'stride': 5})
        with pytest.raises(ValueError, match='path says'):
            agg.discover_runs(tmp_path)


@pytest.fixture(scope='module')
def res(study):
    out = study['tmp'] / 'out'
    return _run(study, out), out


class TestOutputs:
    def test_recomputed_wrmsse_matches_summaries(self, res):
        runs = res[0]['runs']
        assert runs['abs_diff'].max() <= 1e-6
        assert runs['wrmsse_recomputed'].notna().all()

    def test_paired_effects(self, res):
        eff = res[0]['paired_effects']
        m = eff[eff['model'] == 'mamba_global']
        # O1 and O2 seed 42 have all four cells; O1 seed 1 only one -> no effects
        assert sorted(set(zip(m['origin'], m['seed']))) == [('O1', 42), ('O2', 42)]
        assert len(m) == 10
        assert not (eff['model'] == 'lgbm').any()
        for _, r in m.iterrows():
            assert r['delta'] == pytest.approx(r['delta_summary'], abs=5e-6)
            assert r['ci_low'] <= r['delta'] <= r['ci_high']
        piv = m.groupby('effect')['delta'].mean()
        assert piv['stride_nocov'] > 0 and piv['stride_cov'] > 0
        assert piv['cov_at_s5'] < 0 and piv['cov_at_s7'] > 0
        inter = m[m['effect'] == 'interaction'].set_index(['origin', 'seed'])['delta']
        parts = m.pivot_table(index=['origin', 'seed'], columns='effect', values='delta')
        assert inter.to_numpy() == pytest.approx(
            (parts['stride_cov'] - parts['stride_nocov']).to_numpy(), abs=1e-9)

    def test_pooled(self, res):
        pooled = res[0]['pooled_effects']
        p = pooled[pooled['model'] == 'mamba_global'].set_index('effect')
        assert list(p.index) == [e[0] for e in agg.EFFECTS]
        assert (p['n_pairs'] == 2).all()
        assert p.loc['cov_at_s5', 'n_negative'] == 2

    def test_phase_table(self, res):
        ph = res[0]['phase']
        assert ph['matches_expected'].all()
        s7 = ph[ph['stride'] == 7]
        assert (s7['expected_offset'] == 2).all() and (s7['best_shift'] == -2).all()
        assert (ph[ph['stride'] == 5]['expected_offset'] == 0).all()
        # train + val rows: O1's test window ends two horizons before the data
        o1 = ph[ph['origin'] == 'O1']['inference_end'].iloc[0]
        assert o1 == fx.N_DAYS - 3 * fx.HORIZON

    def test_cells_and_markdown(self, res):
        cells = res[0]['cells']
        row = cells[(cells['origin'] == 'O1') & (cells['cell'] == 's7_nocov')
                    & (cells['model'] == 'mamba_global')].iloc[0]
        assert row['n_seeds'] == 2 and row['wrmsse_std'] > 0
        md = (res[1] / 'stride_study.md').read_text()
        assert 'Partial batch' in md and '## (d)' in md and 'O2/s7_cov/seed_1' in md

    def test_include_archive_keeps_batches_apart(self, study):
        out = study['tmp'] / 'out_arch'
        r = _run(study, out, '--include-archive')
        assert '_archive_es' in set(r['runs']['batch'])
        assert '_archive_es' not in set(r['paired_effects']['batch'])   # 1 cell only


def test_summary_mismatch_fails(tmp_path, study):
    root = tmp_path / 'stride'
    for cell in ('s7_nocov', 's5_nocov'):
        _write_run(root / 'O1' / cell / 'seed_42', study['feats'], 'O1', cell, 42,
                   summary_overrides={'wrmsse': 9.0} if cell == 's5_nocov' else None)
    with pytest.raises(AssertionError, match='recomputed WRMSSE'):
        agg.main(['--root', str(root), '--out', str(tmp_path / 'o'),
                  '--features', str(study['proc'] / 'features.parquet'),
                  '--proc-dir', str(study['proc']), '--n-boot', '10',
                  '--baselines-root', ''])


# ── batch C baselines (--baselines-root) ─────────────────────────────────────
def _write_baseline(run_dir: Path, feats, origin, model, seed, scale,
                    deterministic=False, summary_overrides=None):
    fr = origin_frames(feats, fx.HORIZON, origin)
    fc = fx.forecast(feats, fr['days'].test_days, scale=scale, noise=0.3,
                     seed=seed + 7 * len(model))
    S, order, levels = fx.hierarchy()
    r = compute_wrmsse(fr['train_bottom'], fr['test_bottom'], fc, S, order, levels)
    run_dir.mkdir(parents=True)
    fc.to_csv(run_dir / f'{model}_forecasts.csv', index=False)
    s = {'model': model, 'origin': origin, 'seed': seed, 'deterministic': deterministic,
         'git_sha': 'fedcba9876543210', 'wrmsse': round(r['wrmsse'], 6),
         'per_level': {k: round(v, 6) for k, v in r['per_level'].items()},
         'runtime_s': 30.0}
    s.update(summary_overrides or {})
    (run_dir / 'summary.json').write_text(json.dumps(s))
    return s


@pytest.fixture(scope='module')
def bstudy(tmp_path_factory):
    """Mamba s5_cov at O1 (seeds 42, 1) and O2 (42) + batch-C baselines."""
    tmp = tmp_path_factory.mktemp('vsbase')
    feats = fx.features()
    proc = fx.write_proc_dir(tmp / 'proc', feats)
    root, broot = tmp / 'stride', tmp / 'baselines'
    for o, sd in (('O1', 42), ('O1', 1), ('O2', 42)):
        _write_run(root / o / 's5_cov' / f'seed_{sd}', feats, o, 's5_cov', sd)
    _write_run(root / 'O1' / 's7_cov' / 'seed_42', feats, 'O1', 's7_cov', 42)
    for o, sd in (('O1', 42), ('O1', 7), ('O2', 42)):              # O1/7: no Mamba twin
        _write_baseline(broot / 'lightgbm' / o / f'seed_{sd}', feats, o, 'lightgbm', sd, 1.25)
    _write_baseline(broot / 'ets_mint' / 'O1' / 'seed_42', feats, 'O1', 'ets_mint', 42, 1.4,
                    deterministic=True)
    (broot / 'nbeats' / 'O1' / 'seed_42').mkdir(parents=True)      # in progress
    out = tmp / 'out'
    argv = ['--root', str(root), '--out', str(out), '--baselines-root', str(broot),
            '--features', str(proc / 'features.parquet'), '--proc-dir', str(proc),
            '--n-boot', '60']
    assert agg.main(argv) == 0
    res = {n: pd.read_csv(out / f'{n}.csv') for n in
           ('runs', 'cells', 'phase', 'vs_baselines', 'vs_baselines_pooled')}
    return {'tmp': tmp, 'feats': feats, 'proc': proc, 'root': root, 'broot': broot,
            'out': out, **res}


class TestBaselines:
    def test_discover_baselines(self, bstudy):
        b = agg.discover_baselines(bstudy['broot'])
        assert len(b) == 4                         # nbeats dir has no summary yet
        assert set(b['cell']) == {agg.BASELINE_CELL}
        det = b.groupby('model')['deterministic'].agg(set).to_dict()
        assert det == {'ets_mint': {True}, 'lightgbm': {False}}
        assert agg.discover_baselines(bstudy['tmp'] / 'nope').empty
        assert agg.discover_baselines(None).empty

    def test_label_mismatch_is_loud(self, tmp_path, bstudy):
        _write_baseline(tmp_path / 'lightgbm' / 'O1' / 'seed_1', bstudy['feats'], 'O1',
                        'lightgbm', 1, 1.0, summary_overrides={'origin': 'O2'})
        with pytest.raises(ValueError, match='path says'):
            agg.discover_baselines(tmp_path)

    def test_runs_and_cells_include_baselines(self, bstudy):
        runs = bstudy['runs']
        base = runs[runs['cell'] == agg.BASELINE_CELL]
        assert len(base) == 4 and base['wrmsse_recomputed'].notna().all()
        assert base['abs_diff'].max() <= 1e-6       # baseline scores are re-derived too
        cells = bstudy['cells']
        lg = cells[(cells['model'] == 'lightgbm') & (cells['origin'] == 'O1')].iloc[0]
        assert lg['n_seeds'] == 2 and lg['seeds'] == '7,42'
        # no stride, so no aliasing prediction
        assert agg.BASELINE_CELL not in set(bstudy['phase']['cell'])

    def test_pairing(self, bstudy):
        vs = bstudy['vs_baselines']
        got = sorted(zip(vs['baseline'], vs['origin'], vs['seed'], vs['baseline_seed']))
        assert got == sorted([('lightgbm', 'O1', 42, 42), ('lightgbm', 'O2', 42, 42),
                              # deterministic ETS pairs with every Mamba seed at O1
                              ('ets_mint', 'O1', 42, 42), ('ets_mint', 'O1', 1, 42)])
        assert (vs['mamba_cell'] == 's5_cov').all()

    def test_deltas(self, bstudy):
        vs = bstudy['vs_baselines']
        for _, r in vs.iterrows():
            assert r['delta'] == pytest.approx(r['mamba_wrmsse'] - r['baseline_wrmsse'],
                                               abs=5e-6)
            assert r['ci_low'] <= r['delta'] <= r['ci_high']
            assert 0 < r['p_value'] <= 1
        # Mamba s5_cov forecasts the noise-free mean (scale 1.0); the baselines
        # are scaled 1.25 / 1.4, so Mamba wins every pair.
        assert (vs['delta'] < 0).all()
        ets = vs[vs['baseline'] == 'ets_mint']
        assert ets['baseline_wrmsse'].nunique() == 1      # one ETS run, two pairs

    def test_pooled(self, bstudy):
        p = bstudy['vs_baselines_pooled'].set_index('baseline')
        assert p.loc['lightgbm', 'n_pairs'] == 2 and p.loc['ets_mint', 'n_pairs'] == 2
        assert (p['n_mamba_better'] == 2).all()
        vs = bstudy['vs_baselines']
        assert p.loc['ets_mint', 'mean_delta'] == pytest.approx(
            vs[vs['baseline'] == 'ets_mint']['delta'].mean())

    def test_markdown(self, bstudy):
        md = (bstudy['out'] / 'stride_study.md').read_text()
        assert '## (e) Mamba (s5_cov) vs each baseline' in md
        assert 'pairs with every Mamba seed' in md

    def test_no_baselines_root_means_no_section(self, bstudy, tmp_path):
        out = tmp_path / 'o'
        assert agg.main(['--root', str(bstudy['root']), '--out', str(out),
                         '--baselines-root', '', '--n-boot', '10',
                         '--features', str(bstudy['proc'] / 'features.parquet'),
                         '--proc-dir', str(bstudy['proc'])]) == 0
        assert not (out / 'vs_baselines.csv').exists()
        assert '## (e)' not in (out / 'stride_study.md').read_text()
