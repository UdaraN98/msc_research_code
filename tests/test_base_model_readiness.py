"""
A base model that failed to train must not silently feed dependent variants.

Observed: mamba_feat crashed in its validation pass after one epoch and wrote
no weights, yet all three mamba_recon_feat_* variants ran anyway — because
readiness was inferred from `model.net is not None`, and fit() builds the net
before training. The downstream numbers looked entirely plausible.
"""
import sys
from pathlib import Path

import pytest
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from run_mamba_ablation import _ensure_base_weights


class _Model:
    def __init__(self, net=None):
        self.net = net


class TestReadiness:
    def test_ready_when_net_and_weights_both_present(self, tmp_path):
        wt = tmp_path / 'w.pt'; wt.write_bytes(b'x')
        assert _ensure_base_weights(_Model(nn.Linear(2, 2)), wt, tmp_path / 'f.csv',
                                    None, force=False) is True

    def test_not_ready_without_a_net(self, tmp_path):
        wt = tmp_path / 'w.pt'; wt.write_bytes(b'x')
        assert _ensure_base_weights(_Model(None), wt, tmp_path / 'f.csv',
                                    None, force=False) is False

    def test_the_partially_trained_crash(self, tmp_path):
        """The real failure: net populated by fit(), crash before weights saved."""
        wt = tmp_path / 'never_written.pt'
        assert not wt.exists()
        ready = _ensure_base_weights(_Model(nn.Linear(2, 2)), wt,
                                     tmp_path / 'f.csv', None, force=False)
        assert ready is False, \
            'a crashed base model must not be treated as ready for dependents'

    def test_message_names_the_missing_file(self, tmp_path, caplog):
        import logging
        with caplog.at_level(logging.ERROR):
            _ensure_base_weights(_Model(nn.Linear(2, 2)), tmp_path / 'absent.pt',
                                 tmp_path / 'f.csv', None, force=False)
        assert 'absent.pt' in caplog.text
        assert 'partially-trained' in caplog.text
