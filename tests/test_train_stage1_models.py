"""
scripts/train_stage1.py --model: every family trains, predicts, and writes
<model>_weights.pt / <model>_forecasts.csv and a summary that names the model.

Runs main() end-to-end on a tiny synthetic features.parquet on CPU.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import train_stage1  # noqa: E402
from m5_baselines.models import ssm_base  # noqa: E402
from m5_baselines.models.ssm_base import SSMGlobalBase  # noqa: E402

MODELS = ['mamba_global', 's4_global', 'lstm_global', 'mlp_global', 'patchtst_global']


def test_choices_cover_every_family():
    assert sorted(train_stage1.MODELS) == sorted(MODELS)
    for cls in train_stage1.MODELS.values():
        assert issubclass(cls, SSMGlobalBase)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    n_days = 330
    dates = pd.date_range('2015-01-01', periods=n_days, freq='D')
    rng = np.random.default_rng(0)
    rows = []
    for i in range(3):
        sales = rng.integers(0, 8, n_days).astype(float) + 2.0 * (dates.dayofweek >= 5)
        rows.append(pd.DataFrame({
            'id': f'FOODS_1_{i:03d}_CA_1_validation', 'date': dates,
            'd_int': np.arange(1, n_days + 1), 'sales': sales, 'sell_price': 1.0,
            'wday': dates.dayofweek + 1, 'month': dates.month, 'snap': 0,
            'has_event': 0, 'is_sporting': 0, 'is_cultural': 0,
            'is_national': 0, 'is_religious': 0,
        }))
    proc = tmp_path / 'proc'; proc.mkdir()
    pd.concat(rows, ignore_index=True).to_parquet(proc / 'features.parquet')
    base = {'data': {'processed_dir': str(proc)}, 'forecast': {'horizon': 28},
            'models': {'mamba_global': {'d_model': 8, 'n_layers': 1, 'scan_mode': 'parallel'},
                       's4_global': {'d_model': 8, 'n_layers': 1},
                       'lstm_global': {'d_model': 8},
                       'mlp_global': {'d_model': 8},
                       'patchtst_global': {'d_model': 8, 'n_layers': 1}}}
    cell = {'train': {'stride': 5, 'holdout_val': True, 'max_windows': 60},
            'future_covariates': {'enabled': True}}
    (tmp_path / 'base.yaml').write_text(yaml.safe_dump(base))
    (tmp_path / 'cell.yaml').write_text(yaml.safe_dump(cell))
    monkeypatch.setattr(ssm_base, 'setup_device', lambda: torch.device('cpu'))
    return tmp_path


@pytest.mark.parametrize('model', MODELS)
def test_main_runs_every_model(workspace, monkeypatch, model):
    out = workspace / 'out'
    argv = ['train_stage1.py', '--base-config', str(workspace / 'base.yaml'),
            '--config', str(workspace / 'cell.yaml'), '--origin', 'O1',
            '--artifacts-dir', str(out), '--n-series', '3', '--epochs', '1',
            '--seed', '1']
    if model != 'mamba_global':     # the default must stay mamba_global
        argv += ['--model', model]
    monkeypatch.setattr(sys, 'argv', argv)
    train_stage1.main()

    assert (out / f'{model}_weights.pt').exists()
    fc = pd.read_csv(out / f'{model}_forecasts.csv')
    assert len(fc) == 3 * 28 and fc['point_forecast'].notna().all()
    others = [p.name for p in out.glob('*_forecasts.csv')]
    assert others == [f'{model}_forecasts.csv']

    s = json.loads((out / 'stage1_summary.json').read_text())
    assert s['model'] == model
    assert s['epochs'] == 1 and s['epochs_run'] == 1
    assert s['max_windows'] == 60 and s['n_windows'] == 60
    assert s['sampling'] == 'grid'
    assert s['n_windows_before_cap'] > 60
    assert s['best_shift'] in range(-6, 7)
