"""
NN5 stride study (third dataset, daily, P = 7): scripts/train_nn5.py end to
end on a synthetic panel, the issue-day scoring, the configs and the runner.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from m5_baselines.data import nn5 as N
from m5_baselines.models.ssm_base import SEQ_LEN
from m5_baselines.phase_lock import expected_offset, trained_phases

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
FAMILIES = ('mamba_global', 's4_global', 'lstm_global', 'mlp_global')
CELLS = {f's{s}_{c}': (s, c == 'cov') for s in (7, 5, 8, 14) for c in ('nocov', 'cov')}


def _synthetic_long(n_series=3):
    idx = pd.date_range(N.START, N.END, freq='D')
    rng = np.random.default_rng(0)
    w = pd.DataFrame({f'T{i}': 10 + 5 * np.sin(2 * np.pi * idx.dayofweek / 7)
                      + rng.uniform(0, 1, len(idx)) for i in range(1, n_series + 1)},
                     index=idx)
    return N.to_long(w)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv('M5_DEVICE', 'cpu')


# ── entry point ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize('cell', ['s7_cov', 's5_nocov', 's14_nocov'])
def test_train_nn5_end_to_end(cell, tmp_path, monkeypatch):
    import train_nn5 as TN
    monkeypatch.setattr(TN, 'load_nn5', lambda n_series: _synthetic_long())
    monkeypatch.chdir(ROOT)
    out = tmp_path / 'run'
    TN.main(['--model', 'mlp_global', '--config', f'configs/nn5_stride_{cell}.yaml',
             '--origin', 'O1', '--seed', '1', '--artifacts-dir', str(out), '--epochs', '1'])
    s = json.loads((out / 'stage1_summary.json').read_text())
    for k in ('model', 'stride', 'future_covariates', 'origin', 'seed', 'git_sha',
              'val_curve', 'best_epoch', 'best_shift', 'corr_shift0', 'mean_rmsse',
              'mae_rel_snaive', 'snaive_mean_rmsse', 'train_minutes', 'n_windows',
              'expected_offset', 'mean_rmsse_trained', 'mean_rmsse_untrained',
              'mae_rel_snaive_trained', 'mae_rel_snaive_untrained', 'shift_match_frac',
              'n_trained_issue_days', 'issue_day_table', 'predict_seconds', 'clients'):
        assert k in s, k
    stride, cov = CELLS[cell]
    assert s['dataset'] == 'nn5' and s['period'] == 7 and s['evaluation'] == 'issue_days'
    assert s['stride'] == stride and s['origin'] == 'O1' and s['epochs'] == 1
    assert s['future_covariates'] is cov
    assert s['covariate_builder'] == ('daily' if cov else None)
    assert s['device'] == 'cpu'
    assert s['n_issue_days'] == 7
    assert s['test_week'] == ['1997-11-03', '1997-11-09']
    assert s['test_days'] == ['1997-11-03', '1997-12-06']
    assert s['n_series'] == 3 and s['clients'] == ['T1', 'T2', 'T3']
    assert len(s['val_curve']) == 1
    # g = 7 strides train one weekday phase; coprime strides all 7
    assert s['n_trained_issue_days'] == (1 if stride % 7 == 0 else 7)
    if stride % 7:
        assert s['mean_rmsse_untrained'] is None and s['shift_match_frac_untrained'] is None
    # windows: (567 train days - 56 - 28) // stride + 1 per series, all non-zero
    assert s['n_windows'] == 3 * N.windows_per_series(567, stride)
    tab = pd.read_csv(out / 'issue_days.csv')
    assert tab['issue_day'].tolist() == list(range(7))
    assert len(s['issue_day_table']) == 7 and s['issue_day_table'][3]['issue_day'] == 3
    t0 = (pd.Timestamp('1997-11-03') - N.START).days
    assert tab['expected_offset'].tolist() == [
        expected_offset(stride, 7, SEQ_LEN, t0 + d) for d in range(7)]
    assert (tab['trained'] == (tab['expected_offset'] == 0)).all()
    assert sorted(tab['phase']) == list(range(7))         # all seven weekday phases
    assert s['expected_offset'] == tab['expected_offset'][0]
    fc = pd.read_csv(out / 'mlp_global_forecasts.csv', parse_dates=['issue_time', 'date'])
    assert len(fc) == 3 * 7 * 28
    assert list(fc.columns) == ['series_id', 'issue_time', 'date', 'step', 'point_forecast']
    assert (fc['date'] - fc['issue_time'] == fc['step'] * pd.Timedelta(days=1)).all()
    assert fc['date'].max() == pd.Timestamp('1997-12-06')
    for f in ('mlp_global_forecasts.csv', 'mlp_global_weights.pt'):
        m = json.loads((out / (f + '.manifest.json')).read_text())
        assert m['dataset'] == 'nn5'
    assert (out / 'stage1_summary.json').stat().st_mtime_ns >= \
        (out / 'issue_days.csv').stat().st_mtime_ns


def test_horizon_must_be_28(tmp_path):
    import train_nn5 as TN
    with pytest.raises(ValueError, match='nn5_stride_'):
        TN.main(['--model', 'mlp_global',
                 '--config', str(ROOT / 'configs/elec_stride_s24_cov.yaml'),
                 '--base-config', str(ROOT / 'configs/default.yaml'),
                 '--artifacts-dir', str(tmp_path)])


# ── issue-day scoring ────────────────────────────────────────────────────────
def test_positional_rotation_is_found_at_untrained_issue_days():
    """A purely positional forecast (stride 7) is right on the trained weekday
    and rotated by expected_offset on the other six -- which issue_day_eval
    must report as shift matches everywhere and errors only off-phase."""
    import train_nn5 as TN
    long = _synthetic_long(2)
    tr, va, te, sp = N.split_nn5(long, 'O1')
    actuals = pd.concat([tr, va, te])[['id', 'date', 'sales']]
    t0 = int(te.loc[te['date'] == sp.issue_times[0], 't'].iloc[0])
    tp = trained_phases(7, 7, SEQ_LEN)
    rows = []
    for k, g in actuals.groupby('id'):
        s = g.set_index('date')['sales']
        for d, tau in enumerate(sp.issue_times):
            off = expected_offset(7, 7, SEQ_LEN, t0 + d)
            tgt = pd.date_range(tau, periods=28, freq='D')
            # the slot pattern learnt on the trained phase, emitted from tau:
            # rotated by off relative to the actual weekdays
            src = pd.date_range(tau - pd.Timedelta(days=off), periods=28, freq='D')
            rows.append(pd.DataFrame({'series_id': k, 'issue_time': tau, 'date': tgt,
                                      'step': range(28),
                                      'point_forecast': s[src].to_numpy()}))
    preds = pd.concat(rows, ignore_index=True)
    tab, agg = TN.issue_day_eval(tr, actuals, preds, 7, t0)
    assert agg['n_issue_days'] == 7 and agg['n_trained_issue_days'] == len(tp) == 1
    assert agg['shift_match_frac'] == 1.0
    assert agg['mean_rmsse_untrained'] > 3 * agg['mean_rmsse_trained']
    assert (tab.loc[~tab['trained'], 'best_shift'] != 0).all()


# ── configs ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize('cell', sorted(CELLS))
def test_cell_design(cell):
    stride, cov = CELLS[cell]
    c = yaml.safe_load((ROOT / 'configs' / f'nn5_stride_{cell}.yaml').read_text())
    assert c['forecast']['horizon'] == N.HORIZON == 28
    assert c['train']['stride'] == stride
    assert c['train']['holdout_val'] is True
    assert c['train']['early_stopping']['enabled'] is False
    assert c['train'].get('max_windows') is None
    assert c['future_covariates']['enabled'] is cov
    assert c['future_covariates'].get('builder') == ('daily' if cov else None)
    assert c['inference']['phase_aligned'] is False
    for fam in FAMILIES + ('patchtst_global',):
        assert c['models'][fam]['epochs'] == 10, (cell, fam)


def test_pairs_differ_only_in_covariates():
    for s in (7, 5, 8, 14):
        a = yaml.safe_load((ROOT / 'configs' / f'nn5_stride_s{s}_nocov.yaml').read_text())
        b = yaml.safe_load((ROOT / 'configs' / f'nn5_stride_s{s}_cov.yaml').read_text())
        a.pop('future_covariates'), b.pop('future_covariates')
        assert a == b


def test_phase_arithmetic_of_the_cells():
    assert len(trained_phases(7, 7, SEQ_LEN)) == len(trained_phases(14, 7, SEQ_LEN)) == 1
    assert len(trained_phases(5, 7, SEQ_LEN)) == len(trained_phases(8, 7, SEQ_LEN)) == 7
    # s7 and s14 train the same weekday (contexts end at 56 + k*s = 0 mod 7)
    assert trained_phases(7, 7, SEQ_LEN) == trained_phases(14, 7, SEQ_LEN) == [0]
    # the issue week's seven days are offsets 0..6 in some order for s7
    for o in ('O1', 'O2', 'O3'):
        t0 = (pd.Timestamp(N.ORIGIN_TEST_DAYS[o]) - N.START).days
        assert sorted(expected_offset(7, 7, SEQ_LEN, t0 + d) for d in range(7)) == list(range(7))
        assert all(expected_offset(s, 7, SEQ_LEN, t0 + d) == 0
                   for s in (5, 8) for d in range(7))


# ── runner ───────────────────────────────────────────────────────────────────
RUNNER = ROOT / 'scripts' / 'run_stride_study.sh'


def test_runner_dataset_switch():
    src = RUNNER.read_text()
    assert 'ENTRY=scripts/train_nn5.py;         CFG_PREFIX=nn5_stride_' in src
    assert 'ROOT="${ART}/nn5/${MODEL}"' in src
    assert 'ln -sfn "${MAIN}/data/raw/nn5" "${WT}/data/raw/nn5"' in src
    assert '[ ! -e "data/raw/nn5" ]' in src
    assert '(m5|electricity|nn5)' in src
    for c in CELLS:
        assert c in src


def test_runner_nn5_reaches_the_guards(tmp_path):
    """DATASET=nn5 is accepted, roots under ${ART}/nn5/${MODEL} and then hits the
    generic guards (dirty tree, or the unknown cell's missing config): refused,
    nothing launched."""
    env = {'DATASET': 'nn5', 'MODEL': 'mlp_global', 'CELLS': 's99_cov',
           'ART': str(tmp_path / 'art'), 'PATH': '/usr/bin:/bin',
           'LOG': str(tmp_path / 'log.txt')}
    r = subprocess.run(['bash', str(RUNNER)], env=env, capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 1 and 'unknown DATASET' not in r.stderr
    assert 'REFUSING' in r.stdout
    assert (tmp_path / 'art' / 'nn5' / 'mlp_global').is_dir()
    assert not (tmp_path / 'art' / 'nn5' / 'mlp_global' / '.lock').exists()


def test_raw_symlink_is_ignored():
    """A symlinked data/raw/nn5 must not dirty a frozen worktree."""
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', 'data/raw/nn5'], cwd=ROOT)
    assert r.returncode == 0
