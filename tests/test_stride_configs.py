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
FAMILIES = ('mamba_global', 's4_global', 'lstm_global', 'mlp_global', 'patchtst_global')

CELLS = {
    # cell: (stride, covariates, max_windows)
    's7_nocov': (7, False, None), 's7_cov': (7, True, None),
    's5_nocov': (5, False, None), 's5_cov': (5, True, None),
    's8_nocov': (8, False, None), 's8_cov': (8, True, None),
    's14_nocov': (14, False, None), 's14_cov': (14, True, None),
    's5_cov_cm': (5, True, 232275), 's7_cov_cm': (7, True, 232275),
    # remedy comparison (train.sampling)
    's7r_nocov': (7, False, None), 's7r_cov': (7, True, None),
    's7u_nocov': (7, False, None), 's7u_cov': (7, True, None),
    's1_nocov': (1, False, None), 's1_cov': (1, True, None),
}
# train.sampling per cell; absent = the default grid
SAMPLING = {'s7r_nocov': 'random_offset', 's7r_cov': 'random_offset',
            's7u_nocov': 'uniform', 's7u_cov': 'uniform',
            's1_nocov': 'grid', 's1_cov': 'grid'}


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
    assert c['train'].get('sampling', 'grid') == SAMPLING.get(cell, 'grid')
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


def test_remedy_cells_differ_from_s7_only_in_sampling():
    """s7r / s7u are s7 with another train.sampling; nothing else changes."""
    for cov in ('nocov', 'cov'):
        base = _load(f's7_{cov}')
        for r in ('s7r', 's7u'):
            c = _load(f'{r}_{cov}')
            assert c['train'].pop('sampling') == SAMPLING[f'{r}_{cov}']
            assert c == base, (r, cov)


def test_stride1_cells_are_marked_fast_families_only():
    for cov in ('nocov', 'cov'):
        txt = (ROOT / 'configs' / f'stride_s1_{cov}.yaml').read_text()
        assert 'FAST FAMILIES ONLY (MLP/LSTM/S4D)' in txt
        assert '7x the windows of s7' in txt


def test_weekday_only_cells_differ_from_cov_only_in_the_builder():
    for st in (7, 5):
        c = _load(f's{st}_wd')
        assert c['future_covariates'].pop('builder') == 'weekday'
        assert c == _load(f's{st}_cov')


def test_runner_store_runs_have_their_own_root():
    """Another store must never write into the CA_1 tree."""
    src = (ROOT / 'scripts' / 'run_stride_study.sh').read_text()
    assert 'ROOT="${ART}/stores/${STORE}/${MODEL}"' in src
    assert 'EXTRA="--store ${STORE} ${EXTRA}"' in src
