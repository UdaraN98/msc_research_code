"""
Regression test: MambaDiffReconModel.__init__ reconstructs a minimal config
for super().__init__() (merging models.mamba_global with mamba_recon
overrides). SSMGlobalBase reads loss/conditioning/train from the TOP LEVEL
of config, not from models.mamba_global — if those sections aren't
forwarded through the reconstruction, they silently vanish (found while
wiring Exp F3's hier_film flag: it never reached MambaTreeScanModel despite
being set correctly in the merged experiment config).
"""
import copy

import yaml

from m5_baselines.models.mamba_recon import MambaDiffReconModel


def _base_config():
    with open('configs/default.yaml') as f:
        return yaml.safe_load(f)


class TestTopLevelConfigForwarding:
    def test_conditioning_section_reaches_instance(self):
        config = copy.deepcopy(_base_config())
        config['conditioning']['hier_film'] = True
        config['conditioning']['per_series_affine'] = True
        model = MambaDiffReconModel(config)
        assert model.cond_hier_film is True
        assert model.cond_per_series is True

    def test_loss_section_reaches_instance(self):
        config = copy.deepcopy(_base_config())
        config['loss']['type'] = 'tweedie'
        config['loss']['tweedie_p'] = 1.2
        model = MambaDiffReconModel(config)
        assert model.loss_type == 'tweedie'
        assert model.tweedie_p == 1.2

    def test_train_section_reaches_instance(self):
        config = copy.deepcopy(_base_config())
        config['train']['autocast'] = True
        config['train']['compile'] = True
        model = MambaDiffReconModel(config)
        assert model.autocast_enabled is True
        assert model.compile_enabled is True

    def test_defaults_unaffected_when_sections_absent(self):
        """Forwarding an empty/missing section must not change existing defaults."""
        config = copy.deepcopy(_base_config())
        model = MambaDiffReconModel(config)
        assert model.cond_hier_film is False
        assert model.loss_type == 'mse'
        assert model.autocast_enabled is False
