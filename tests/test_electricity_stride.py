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
from m5_baselines.evaluation.flat_metrics import (flat_scores, issue_rows, scores_from_rows,
                                                  seasonal_naive)
from m5_baselines.phase_lock import expected_offset, trained_phases
from m5_baselines.models.ssm_base import SEQ_LEN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
FAMILIES = ('mamba_global', 's4_global', 'lstm_global', 'mlp_global', 'patchtst_global')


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
              'mae_rel_snaive', 'train_minutes', 'n_windows', 'expected_offset',
              'mean_rmsse_trained', 'mean_rmsse_untrained', 'mae_rel_snaive_trained',
              'mae_rel_snaive_untrained', 'shift_match_frac', 'n_trained_issue_hours',
              'issue_hour_table', 'predict_seconds', 'sampling'):
        assert k in s, k
    assert s['sampling'] == 'grid'
    stride = int(cell[1:3])
    assert s['stride'] == stride and s['origin'] == 'O1' and s['epochs'] == 1
    assert s['future_covariates'] is cell.endswith('_cov')
    assert s['covariate_builder'] == ('hourly' if cell.endswith('_cov') else None)
    assert s['evaluation'] == 'issue_hours' and s['n_issue_hours'] == 24
    assert s['test_day'] == ['2014-11-18 00:00:00', '2014-11-18 23:00:00']
    assert s['test_hours'] == ['2014-11-18 00:00:00', '2014-11-19 22:00:00']
    assert s['n_series'] == 3 and len(s['val_curve']) == 1
    # s24: one trained phase; s25: all 24
    assert s['n_trained_issue_hours'] == (1 if stride == 24 else 24)
    if stride == 25:
        assert s['mean_rmsse_untrained'] is None and s['shift_match_frac_untrained'] is None
    tab = pd.read_csv(out / 'issue_hours.csv')
    assert tab['issue_hour'].tolist() == list(range(24))
    assert len(s['issue_hour_table']) == 24
    assert s['issue_hour_table'][5]['issue_hour'] == 5
    # expected offsets follow phase_lock at each issue hour's context end
    t0 = int((pd.Timestamp('2014-11-18') - E.START) / pd.Timedelta(hours=1))
    assert tab['expected_offset'].tolist() == [
        expected_offset(stride, 24, SEQ_LEN, t0 + h) for h in range(24)]
    assert (tab['trained'] == (tab['expected_offset'] == 0)).all()
    assert s['expected_offset'] == tab['expected_offset'][0]
    fc = pd.read_csv(out / 'mlp_global_forecasts.csv', parse_dates=['issue_time', 'date'])
    assert len(fc) == 3 * 24 * 24
    assert list(fc.columns) == ['series_id', 'issue_time', 'date', 'step', 'point_forecast']
    assert (fc['date'] - fc['issue_time'] == fc['step'] * pd.Timedelta(hours=1)).all()
    for f in ('mlp_global_forecasts.csv', 'mlp_global_weights.pt'):
        assert (out / (f + '.manifest.json')).exists()
    # summary is written last
    assert (out / 'stage1_summary.json').stat().st_mtime_ns >= \
        (out / 'mlp_global_forecasts.csv.manifest.json').stat().st_mtime_ns
    assert (out / 'stage1_summary.json').stat().st_mtime_ns >= \
        (out / 'issue_hours.csv').stat().st_mtime_ns


# ── issue-hour scoring ───────────────────────────────────────────────────────
def _issue_preds(actuals, issues, fn, H=24):
    """predict_at-shaped frame: forecast = fn(y_targets, issue_index)."""
    rows = []
    for k, g in actuals.groupby('id'):
        s = g.set_index('date')['sales']
        for i, tau in enumerate(issues):
            tgt = pd.date_range(tau, periods=H, freq='h')
            rows.append(pd.DataFrame({'series_id': k, 'issue_time': tau, 'date': tgt,
                                      'step': range(H),
                                      'point_forecast': fn(s[tgt].to_numpy(), i)}))
    return pd.concat(rows, ignore_index=True)


class TestIssueScoring:
    def test_single_issue_time_equals_flat_scores(self):
        hist, test = _panel()
        tau = test['date'].min()
        preds = _issue_preds(pd.concat([hist, test]), [tau], lambda y, i: y + 0.3)
        rows = issue_rows(pd.concat([hist, test]), preds, 24)
        got = scores_from_rows(hist, rows)
        want = flat_scores(hist, hist, test, preds.drop(columns=['issue_time', 'step']), 24)
        for k in want:
            assert got[k] == pytest.approx(want[k]), k

    def test_seasonal_naive_uses_only_hours_before_the_issue_time(self):
        hist, test = _panel(n_hist=96, H=47)
        allr = pd.concat([hist, test])
        issues = pd.date_range(test['date'].min(), periods=24, freq='h')
        rows = issue_rows(allr, _issue_preds(allr, issues, lambda y, i: y), 24)
        s = allr[allr['id'] == 'b'].set_index('date')['sales']
        for tau in issues[[0, 7, 23]]:
            r = rows[(rows['id'] == 'b') & (rows['issue_time'] == tau)]
            ctx = s[s.index < tau].to_numpy()
            np.testing.assert_allclose(r['sn'].to_numpy(), seasonal_naive(ctx, 24, 24))
            np.testing.assert_allclose(r['y'].to_numpy(),
                                       s[pd.date_range(tau, periods=24, freq='h')].to_numpy())

    def test_missing_target_actual_raises(self):
        hist, test = _panel()
        allr = pd.concat([hist, test])
        preds = _issue_preds(allr, [test['date'].min()], lambda y, i: y)
        with pytest.raises(ValueError, match='no actual'):
            issue_rows(allr.iloc[:-1], preds, 24)

    def test_positional_rotation_is_found_at_untrained_issue_hours(self):
        """A forecast rotated by expected_offset at every issue hour is what a
        purely positional s8 model would emit: the table must flag exactly the
        untrained issue hours and every best_shift must match its offset."""
        import train_electricity as TE
        d = pd.date_range('2014-11-10', '2014-11-19 22:00', freq='h')
        y = 5 + np.sin(2 * np.pi * d.hour / 24) + (d.hour == 18) * 3.0 + (d.hour == 7) * 1.5
        actuals = pd.DataFrame({'id': 'a', 'date': d, 'sales': y})
        issues = pd.date_range('2014-11-18', periods=24, freq='h')
        t0 = 24 * 1000                      # any midnight
        offs = [expected_offset(8, 24, SEQ_LEN, t0 + h) for h in range(24)]
        preds = _issue_preds(actuals, issues, lambda yt, i: np.roll(yt, offs[i]))
        train = actuals[actuals['date'] < '2014-11-17']
        tab, agg = TE.issue_hour_eval(train, actuals, preds, 8, t0)
        assert tab['trained'].tolist() == [o == 0 for o in offs]
        assert agg['n_trained_issue_hours'] == 3
        assert tab['shift_matches_offset'].all() and agg['shift_match_frac'] == 1.0
        assert (tab['best_shift'] == [(-o + 12) % 24 - 12 for o in offs]).all()
        assert agg['mean_rmsse_trained'] == pytest.approx(0.0)
        assert agg['mean_rmsse_untrained'] > 0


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
    """What each stride samples, and where the issue-hour contexts land.

    Contexts end at t = 56 + k*s.  At issue hour 0 (a midnight, t = 24*d) s24
    rotates by 16 h and s12 by 4 h, while s8 (3 of 24 phases) happens to
    cover midnight -- which is why a midnight-only evaluation hid s8's
    partial aliasing.  Over all 24 issue hours s8 is aligned at 3 and rotated
    at 21; s25/s23 see all 24 phases.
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
    by_hour = {s: [expected_offset(s, 24, SEQ_LEN, end + h) for h in range(24)]
               for s in (24, 12, 8, 25, 23)}
    assert sum(o == 0 for o in by_hour[24]) == 1
    assert sum(o == 0 for o in by_hour[12]) == 2
    assert sum(o == 0 for o in by_hour[8]) == 3
    assert by_hour[8][:9] == [0, 1, 2, 3, 4, 5, 6, 7, 0]
    assert all(o == 0 for o in by_hour[25] + by_hour[23])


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


def test_mamba_cell_subset_is_documented():
    """Mamba runs s24 vs s25 only on electricity (a runtime choice, not code)."""
    usage = 'CELLS="s24_nocov s24_cov s25_nocov s25_cov"'
    assert usage in RUNNER.read_text()
    for cell in CELLS:
        assert usage in (ROOT / 'configs' / f'elec_stride_{cell}.yaml').read_text(), cell


def test_runner_refuses_unknown_dataset():
    r = subprocess.run(['bash', str(RUNNER)], env={'DATASET': 'cifar', 'PATH': '/usr/bin:/bin'},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and 'unknown DATASET' in r.stderr


def test_raw_symlink_is_ignored():
    """A symlinked data/raw/electricity must not dirty a frozen worktree."""
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', 'data/raw/electricity'],
                       cwd=ROOT)
    assert r.returncode == 0
