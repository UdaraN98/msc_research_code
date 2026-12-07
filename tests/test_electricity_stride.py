"""
Electricity stride study: flat metrics, the entry point, the cell configs and
the DATASET switch in the runner.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from m5_baselines.data import electricity as E
from m5_baselines.evaluation.flat_metrics import flat_scores, seasonal_naive
from m5_baselines.phase_lock import expected_offset, trained_phases
from m5_baselines.models.ssm_base import SEQ_LEN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
FAMILIES = ('mamba_global', 's4_global', 'lstm_global', 'mlp_global')


# ── metrics ──────────────────────────────────────────────────────────────────
def _panel(n_hist=96, H=24):
    d = pd.date_range('2014-01-01', periods=n_hist + H, freq='h')
    rows = []
    for k, amp in (('a', 1.0), ('b', 10.0)):
        y = amp * (2 + np.sin(2 * np.pi * d.hour / 24)) + np.arange(len(d)) * 0.01
        rows.append(pd.DataFrame({'id': k, 'date': d, 'sales': y}))
    f = pd.concat(rows, ignore_index=True)
    cut = d[n_hist]
    return f[f['date'] < cut], f[f['date'] >= cut]


def _preds(test, col='sales', shift=0.0):
    return pd.DataFrame({'series_id': test['id'], 'date': test['date'],
                         'point_forecast': test[col] + shift})


class TestFlatMetrics:
    def test_seasonal_naive_repeats_last_season(self):
        assert seasonal_naive(np.arange(30), 5, 24).tolist() == [6, 7, 8, 9, 10]
        assert seasonal_naive(np.arange(4), 6, 2).tolist() == [2, 3, 2, 3, 2, 3]

    def test_perfect_forecast(self):
        hist, test = _panel()
        s = flat_scores(hist, hist, test, _preds(test), 24)
        assert s['mean_rmsse'] == 0.0 and s['mae_rel_snaive'] == 0.0
        assert s['n_scored_series'] == 2

    def test_seasonal_naive_scores_one(self):
        hist, test = _panel()
        sn = []
        for k, g in test.groupby('id'):
            ctx = hist[hist['id'] == k].sort_values('date')['sales'].to_numpy()
            sn.append(pd.DataFrame({'series_id': k, 'date': g['date'],
                                    'point_forecast': seasonal_naive(ctx, len(g), 24)}))
        s = flat_scores(hist, hist, test, pd.concat(sn), 24)
        assert s['mae_rel_snaive'] == pytest.approx(1.0)
        assert s['mean_rmsse'] == pytest.approx(s['snaive_mean_rmsse'])

    def test_rmsse_by_hand(self):
        hist, test = _panel()
        s = flat_scores(hist, hist, test, _preds(test, shift=0.5), 24)
        want = []
        for k in ('a', 'b'):
            y = hist[hist['id'] == k].sort_values('date')['sales'].to_numpy()
            want.append(0.5 / math.sqrt(np.mean(np.diff(y) ** 2)))
        assert s['mean_rmsse'] == pytest.approx(np.mean(want))

    def test_missing_forecast_raises(self):
        hist, test = _panel()
        with pytest.raises(ValueError, match='no forecast'):
            flat_scores(hist, hist, test, _preds(test).iloc[:-1], 24)


# ── entry point ──────────────────────────────────────────────────────────────
def _synthetic_long(n_clients=3):
    idx = pd.date_range(E.START, E.END, freq='h')
    rng = np.random.default_rng(0)
    w = pd.DataFrame({f'MT_{i:03d}': 10 + 5 * np.sin(2 * np.pi * idx.hour / 24)
                      + rng.uniform(0, 1, len(idx)) for i in range(1, n_clients + 1)},
                     index=idx)
    return E.to_long(w)


@pytest.mark.parametrize('cell', ['s24_cov', 's25_nocov'])
def test_train_electricity_end_to_end(cell, tmp_path, monkeypatch):
    import train_electricity as TE
    monkeypatch.setattr(TE, 'load_electricity', lambda n_clients: _synthetic_long())
    monkeypatch.chdir(ROOT)
    out = tmp_path / 'run'
    TE.main(['--model', 'mlp_global', '--config', f'configs/elec_stride_{cell}.yaml',
             '--origin', 'O1', '--seed', '1', '--artifacts-dir', str(out),
             '--n-series', '3', '--epochs', '1'])
    s = json.loads((out / 'stage1_summary.json').read_text())
    for k in ('model', 'stride', 'future_covariates', 'origin', 'seed', 'git_sha',
              'val_curve', 'best_epoch', 'best_shift', 'corr_shift0', 'mean_rmsse',
              'mae_rel_snaive', 'train_minutes', 'n_windows', 'expected_offset'):
        assert k in s, k
    stride = int(cell[1:3])
    assert s['stride'] == stride and s['origin'] == 'O1' and s['epochs'] == 1
    assert s['future_covariates'] is cell.endswith('_cov')
    assert s['covariate_builder'] == ('hourly' if cell.endswith('_cov') else None)
    assert s['test_hours'] == ['2014-12-29 00:00:00', '2014-12-29 23:00:00']
    assert s['n_series'] == 3 and len(s['val_curve']) == 1
    fc = pd.read_csv(out / 'mlp_global_forecasts.csv')
    assert len(fc) == 3 * 24
    for f in ('mlp_global_forecasts.csv', 'mlp_global_weights.pt'):
        assert (out / (f + '.manifest.json')).exists()
    # summary is written last
    assert (out / 'stage1_summary.json').stat().st_mtime_ns >= \
        (out / 'mlp_global_forecasts.csv.manifest.json').stat().st_mtime_ns


def test_phase_check_finds_a_rotation():
    import train_electricity as TE
    d = pd.date_range('2014-12-29', periods=24, freq='h')
    y = 5 + np.sin(2 * np.pi * d.hour / 24) + (d.hour == 18) * 3.0
    test = pd.DataFrame({'id': 'a', 'date': d, 'sales': y})
    preds = pd.DataFrame({'series_id': 'a', 'date': d, 'point_forecast': np.roll(y, 8)})
    assert TE.phase_check(test, preds)['best_shift'] == -8
    preds['point_forecast'] = y
    assert TE.phase_check(test, preds)['best_shift'] == 0


def test_horizon_must_be_the_period(tmp_path):
    import train_electricity as TE
    with pytest.raises(ValueError, match='horizon'):
        TE.main(['--model', 'mlp_global', '--config', str(ROOT / 'configs/stride_s5_cov.yaml'),
                 '--base-config', str(ROOT / 'configs/default.yaml'),
                 '--artifacts-dir', str(tmp_path)])


# ── configs ──────────────────────────────────────────────────────────────────
CELLS = {f's{s}_{c}': (s, c == 'cov') for s in (24, 12, 8, 25, 23) for c in ('nocov', 'cov')}


@pytest.mark.parametrize('cell', sorted(CELLS))
def test_cell_design(cell):
    stride, cov = CELLS[cell]
    c = yaml.safe_load((ROOT / 'configs' / f'elec_stride_{cell}.yaml').read_text())
    assert c['forecast']['horizon'] == 24
    assert c['train']['stride'] == stride
    assert c['train']['holdout_val'] is True
    assert c['train']['early_stopping']['enabled'] is False
    assert c['train'].get('max_windows') is None
    assert c['future_covariates']['enabled'] is cov
    assert c['future_covariates'].get('builder') == ('hourly' if cov else None)
    assert c['inference']['phase_aligned'] is False
    for fam in FAMILIES:
        assert c['models'][fam]['epochs'] == 10, (cell, fam)


def test_pairs_differ_only_in_covariates():
    for s in (24, 12, 8, 25, 23):
        a = yaml.safe_load((ROOT / 'configs' / f'elec_stride_s{s}_nocov.yaml').read_text())
        b = yaml.safe_load((ROOT / 'configs' / f'elec_stride_s{s}_cov.yaml').read_text())
        a.pop('future_covariates'), b.pop('future_covariates')
        assert a == b


def test_phase_arithmetic_of_the_cells():
    """What each stride samples, and where the (midnight) test contexts land.

    Contexts end at t = 56 + k*s; every origin's inference context ends at a
    midnight, t = 24*d.  So s24 rotates by 16 h, s12 by 4 h, while s8 (3 of
    24 phases) happens to cover midnight and is aligned; s25/s23 see all 24.
    """
    end = 24 * 1000
    assert len(trained_phases(24, 24, SEQ_LEN)) == 1
    assert len(trained_phases(12, 24, SEQ_LEN)) == 2
    assert len(trained_phases(8, 24, SEQ_LEN)) == 3
    assert len(trained_phases(25, 24, SEQ_LEN)) == len(trained_phases(23, 24, SEQ_LEN)) == 24
    assert expected_offset(24, 24, SEQ_LEN, end) == 16
    assert expected_offset(12, 24, SEQ_LEN, end) == 4
    assert expected_offset(8, 24, SEQ_LEN, end) == 0
    assert expected_offset(25, 24, SEQ_LEN, end) == expected_offset(23, 24, SEQ_LEN, end) == 0


# ── runner ───────────────────────────────────────────────────────────────────
RUNNER = ROOT / 'scripts' / 'run_stride_study.sh'


def test_runner_dataset_switch():
    src = RUNNER.read_text()
    assert 'ENTRY=scripts/train_electricity.py; CFG_PREFIX=elec_stride_' in src
    assert 'ENTRY=scripts/train_stage1.py;      CFG_PREFIX=stride_' in src
    assert 'ROOT="${ART}/electricity/${MODEL}"' in src
    assert '"$PY" -u "$ENTRY"' in src
    assert '--config "configs/${CFG_PREFIX}${C}.yaml"' in src
    assert 'DATASET="$DATASET"' in src          # survives the frozen re-exec
    assert 'ln -sfn "${MAIN}/data/raw/electricity"' in src
    for c in CELLS:
        assert c in src                             # default electricity cells


def test_runner_refuses_unknown_dataset():
    r = subprocess.run(['bash', str(RUNNER)], env={'DATASET': 'cifar', 'PATH': '/usr/bin:/bin'},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and 'unknown DATASET' in r.stderr


def test_raw_symlink_is_ignored():
    """A symlinked data/raw/electricity must not dirty a frozen worktree."""
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', 'data/raw/electricity'],
                       cwd=ROOT)
    assert r.returncode == 0
