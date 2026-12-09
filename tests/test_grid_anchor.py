"""
train.grid_anchor (phase-aligned control, review point 2).

'end' anchors the stride grid on the last valid window start, so the last
training context ends 2H steps before the forecast context; with 2H = 0 mod s
every training context ends on the forecast's phase.
"""
from pathlib import Path

import pytest
import yaml

from m5_baselines.models.mlp_global import MLPGlobalModel
from m5_baselines.models.ssm_base import SEQ_LEN

ROOT = Path(__file__).resolve().parent.parent
H = 28


def _model(**train):
    return MLPGlobalModel({'forecast': {'horizon': H},
                           'train': {'stride': 7, **train},
                           'models': {'mlp_global': {}}})


def test_default_is_start_and_unchanged():
    m = _model()
    assert m.grid_anchor == 'start'
    assert list(m._window_starts(200, None)) == list(range(0, 200 - SEQ_LEN - H + 1, 7))


@pytest.mark.parametrize('n_days', [200, 201, 203, 1885])
def test_end_anchor_last_start_and_phase(n_days):
    m = _model(grid_anchor='end')
    starts = list(m._window_starts(n_days, None))
    n_valid = n_days - SEQ_LEN - H + 1
    assert starts[-1] == n_valid - 1
    assert all(b - a == 7 for a, b in zip(starts, starts[1:]))
    assert starts[0] < 7
    # context end of every window vs the forecast context after an H-step val
    # window: hist_len = n_days + H, forecast context ends at hist_len - 1.
    for s in starts:
        assert ((n_days + H - 1) - (s + SEQ_LEN - 1)) % 7 == 0
    # same window count as the start-anchored grid (within one)
    assert abs(len(starts) - len(_model()._window_starts(n_days, None))) <= 1


def test_bad_values_refused():
    with pytest.raises(ValueError):
        _model(grid_anchor='middle')
    with pytest.raises(ValueError):
        _model(grid_anchor='end', sampling='uniform')


@pytest.mark.parametrize('cfg', ['stride_s7a_cov', 'stride_s7a_nocov',
                                 'nn5_stride_s7a_cov', 'nn5_stride_s7a_nocov'])
def test_aligned_configs(cfg):
    c = yaml.safe_load((ROOT / 'configs' / f'{cfg}.yaml').read_text())
    assert c['train']['stride'] == 7 and c['train']['grid_anchor'] == 'end'
    assert c['train'].get('sampling', 'grid') == 'grid'
    assert c['future_covariates']['enabled'] == cfg.endswith('_cov')


def test_count_matched_nocov_matches_cov():
    a = yaml.safe_load((ROOT / 'configs' / 'stride_s5_cov_cm.yaml').read_text())
    b = yaml.safe_load((ROOT / 'configs' / 'stride_s5_nocov_cm.yaml').read_text())
    assert a['train'] == b['train']
    assert b['future_covariates']['enabled'] is False
