"""scripts/audit_phase.py: phase audit of a forecast file against actuals."""
import importlib.util
from pathlib import Path

import pytest

from m5_baselines.data.splits import split_days
from tests import study_fixtures as fx

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('audit_phase', ROOT / 'scripts' / 'audit_phase.py')
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)

FEATS = fx.features()
O1 = split_days(fx.N_DAYS, fx.HORIZON, 'O1')     # history before test = 156 rows
ACT = FEATS[['id', 'date', 'sales']]


def _fc(rotate):
    return fx.forecast(FEATS, O1.test_days, rotate=rotate, noise=0.0)


class TestAudit:
    def test_phase_locked_forecast(self):
        r = ap.audit(_fc(2), ACT, 7, stride=7, context_len=56)
        assert r['history_end'] == 156 and r['history_end_source'].startswith('inferred')
        assert r['expected_offset'] == 2 and r['best_shift'] == -2
        assert r['verdict'].startswith('ROTATED') and 'PHASE-LOCKED' in r['verdict']

    def test_aligned_forecast(self):
        r = ap.audit(_fc(0), ACT, 7, stride=5, context_len=56)
        assert r['expected_offset'] == 0 and r['verdict'].startswith('ALIGNED')

    def test_aligned_despite_aliasing_is_flagged(self):
        r = ap.audit(_fc(0), ACT, 7, stride=7, context_len=56)
        assert r['verdict'].startswith('ALIGNED') and 'not reading phase' in r['verdict']

    def test_rotation_not_explained_by_aliasing(self):
        r = ap.audit(_fc(3), ACT, 7, stride=7, context_len=56)
        assert r['best_shift'] == -3 and 'NOT explained' in r['verdict']

    def test_no_stride_means_no_prediction(self):
        r = ap.audit(_fc(2), ACT, 7)
        assert r['expected_offset'] is None and '--stride' in r['verdict']

    def test_end_anchor(self):
        # trained on 128 rows with 28-day targets, predicting after 28 more:
        # offset (156 - (128 - 28)) mod 7 = 0 -> rotation is NOT aliasing
        r = ap.audit(_fc(2), ACT, 7, stride=7, context_len=56, anchor='end',
                     history_end=156, series_end=128, output_len=28)
        assert r['expected_offset'] == 0 and 'NOT explained' in r['verdict']
        # with 30-day targets: (156 - 98) mod 7 = 2
        r = ap.audit(_fc(2), ACT, 7, stride=7, context_len=56, anchor='end',
                     history_end=156, series_end=128, output_len=30)
        assert r['expected_offset'] == 2 and 'PHASE-LOCKED' in r['verdict']


def test_cli_with_parquet_and_csv_actuals(tmp_path, capsys):
    fc_path = tmp_path / 'fc.csv'
    _fc(2).to_csv(fc_path, index=False)
    pq = fx.write_proc_dir(tmp_path / 'proc', FEATS) / 'features.parquet'
    csv = tmp_path / 'act.csv'
    ACT.to_csv(csv, index=False)
    for actuals in (pq, csv):
        rc = ap.main([str(fc_path), '--actuals', str(actuals), '--period', '7',
                      '--stride', '7', '--context-len', '56', '--strict'])
        out = capsys.readouterr().out
        assert rc == 1
        assert 'best shift = -2' in out and 'expected offset 2' in out
        assert 'verdict       ROTATED' in out


def test_cli_requires_period(tmp_path):
    with pytest.raises(SystemExit):
        ap.main([str(tmp_path / 'x.csv'), '--actuals', 'y.csv'])
