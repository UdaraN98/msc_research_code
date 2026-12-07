"""
Stride-study cells and runner: the design the configs encode.

Batch A: s7/s5 x nocov/cov.  Batch B adds s8 (P+1, coprime), s14 (g = 7, half
the windows) and the count-matched s5/s7 cov cells, and runs every cell for
each model family via MODEL in scripts/run_stride_study.sh.
"""
import math
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = ('mamba_global', 's4_global', 'lstm_global', 'mlp_global')

CELLS = {
    # cell: (stride, covariates, max_windows)
    's7_nocov': (7, False, None), 's7_cov': (7, True, None),
    's5_nocov': (5, False, None), 's5_cov': (5, True, None),
    's8_nocov': (8, False, None), 's8_cov': (8, True, None),
    's14_nocov': (14, False, None), 's14_cov': (14, True, None),
    's5_cov_cm': (5, True, 232275), 's7_cov_cm': (7, True, 232275),
}


def _load(cell):
    return yaml.safe_load((ROOT / 'configs' / f'stride_{cell}.yaml').read_text())


@pytest.mark.parametrize('cell', sorted(CELLS))
def test_cell_design(cell):
    stride, cov, mw = CELLS[cell]
    c = _load(cell)
    assert c['train']['stride'] == stride
    assert c['train']['holdout_val'] is True
    assert c['train']['early_stopping']['enabled'] is False
    assert c['train'].get('max_windows') == mw
    assert c['future_covariates']['enabled'] is cov
    assert c['inference']['phase_aligned'] is False
    # one fixed epoch budget for every family the runner can select
    for fam in FAMILIES:
        assert c['models'][fam]['epochs'] == 10, (cell, fam)


def test_phase_coverage_of_new_strides():
    assert math.gcd(8, 7) == 1      # P+1: coprime, all weekday phases
    assert math.gcd(14, 7) == 7     # 2P: phase-locked like stride 7


def test_count_matched_cells_share_one_cap():
    a, b = _load('s5_cov_cm'), _load('s7_cov_cm')
    assert a['train']['max_windows'] == b['train']['max_windows']
    del a['train']['max_windows'], b['train']['max_windows']
    a['train'].pop('stride'), b['train'].pop('stride')
    assert a == b                   # nothing else differs


def test_runner_parses():
    subprocess.run(['bash', '-n', str(ROOT / 'scripts' / 'run_stride_study.sh')], check=True)


def test_runner_keeps_mamba_layout():
    """batch A and RESUME depend on ${ART}/${O}/${C}/seed_${SEED} for Mamba."""
    src = (ROOT / 'scripts' / 'run_stride_study.sh').read_text()
    assert 'mamba_global) ROOT="$ART" ;;' in src
    assert 'ROOT="${ART}/${MODEL}"' in src
    assert 'dir="${ROOT}/${O}/${C}/seed_${SEED}"' in src
    assert '--model "$MODEL"' in src
