"""Guards that stop a failed Stage-2 run from entering the results table.

The first regeneration attempt of the Part I ablation produced entirely-NaN
forecasts for four of ten variants and carried them all the way into
`mamba_ablation_results.csv`, where they read as ordinary rows. Nothing
crashed. These tests pin the two places that now refuse:

  * `assert_finite_loss` — during Stage-2, before the optimiser step that
    would spread a NaN loss across every weight;
  * `_assert_forecasts_usable` — at the point of writing the forecast cache,
    the last moment before a bad artefact becomes a table row.

See the header of `scripts/run_task1_regeneration.sh` for why the run failed.
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import torch

from m5_baselines.models.mamba_recon import assert_finite_loss

ROOT = Path(__file__).resolve().parent.parent


def _load_ablation_module():
    """Import scripts/run_mamba_ablation.py, which is a script, not a package."""
    spec = importlib.util.spec_from_file_location(
        'run_mamba_ablation', ROOT / 'scripts' / 'run_mamba_ablation.py'
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frame(values):
    return pd.DataFrame({
        'series_id': [f's{i}' for i in range(len(values))],
        'date': pd.date_range('2016-04-25', periods=len(values)),
        'point_forecast': values,
    })


class TestAssertFiniteLoss:
    def test_passes_on_finite_loss(self):
        assert_finite_loss(torch.tensor(2.08719), 1, 10, 'levelwise_wls')

    def test_passes_on_zero(self):
        assert_finite_loss(torch.tensor(0.0), 3, 10, 'wrmsse')

    @pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
    def test_raises_on_non_finite(self, bad):
        with pytest.raises(RuntimeError, match='non-finite'):
            assert_finite_loss(torch.tensor(bad), 2, 10, 'levelwise_wls')

    def test_message_names_epoch_and_method(self):
        """The failure has to be attributable without re-running it."""
        with pytest.raises(RuntimeError) as e:
            assert_finite_loss(torch.tensor(float('nan')), 2, 10, 'sharq_inspired')
        msg = str(e.value)
        assert 'sharq_inspired' in msg
        assert '2/10' in msg


class TestAssertForecastsUsable:
    def setup_method(self):
        self.guard = _load_ablation_module()._assert_forecasts_usable

    def test_accepts_clean_forecasts(self):
        self.guard(_frame([0.5, 1.5, 2.5]), 'mamba_recon_wrmsse')

    def test_accepts_all_zero_forecasts(self):
        """Zeros are a legitimate forecast for sparse retail demand, not a failure."""
        self.guard(_frame([0.0, 0.0, 0.0]), 'mamba_global')

    def test_rejects_all_nan(self):
        with pytest.raises(RuntimeError, match='NaN'):
            self.guard(_frame([float('nan')] * 3), 'mamba_recon_levelwise_wls')

    def test_rejects_partial_nan(self):
        """Partial NaN is the more dangerous case: it still scores."""
        with pytest.raises(RuntimeError, match='NaN'):
            self.guard(_frame([1.0, float('nan'), 2.0]), 'mamba_recon_feat_wrmsse')

    def test_message_names_the_variant(self):
        with pytest.raises(RuntimeError) as e:
            self.guard(_frame([float('nan')] * 2), 'mamba_recon_erm')
        assert 'mamba_recon_erm' in str(e.value)

    def test_rejects_missing_column(self):
        bad = pd.DataFrame({'series_id': ['a'], 'date': ['2016-04-25']})
        with pytest.raises(RuntimeError, match='point_forecast'):
            self.guard(bad, 'mamba_global')


class TestIsolationFlags:
    """`--only` and `--stage1-only` are what give each row its own interpreter."""

    def setup_method(self):
        self.mod = _load_ablation_module()

    def test_runner_declares_both_flags(self):
        """Contract test: the regeneration script invokes these by name, so
        removing or renaming one silently breaks per-variant isolation."""
        src = (ROOT / 'scripts' / 'run_mamba_ablation.py').read_text()
        assert "'--only'" in src
        assert "'--stage1-only'" in src

    def test_regeneration_script_uses_one_process_per_variant(self):
        """The whole point of the rewrite: no single invocation runs the sweep."""
        sh = (ROOT / 'scripts' / 'run_task1_regeneration.sh').read_text()
        assert '--only' in sh
        assert '--stage1-only' in sh
        assert '--force' not in sh, (
            '--force clears every cached variant, so using it per-variant would '
            'delete the variants already completed in this run'
        )

    def test_every_swept_variant_is_health_checked(self):
        """A variant the runner produces but the checker ignores could go NaN
        unnoticed, which is the exact failure mode being fixed."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'check_regen_health', ROOT / 'scripts' / 'check_regen_health.py')
        chk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(chk)

        expected = set(chk.EXPECTED)
        swept = {'mamba_global', 'mamba_feat'}
        swept |= {f'mamba_recon_{m}' for m in self.mod.RECON_METHODS}
        swept |= {f'mamba_recon_feat_{m}' for m in self.mod.FEAT_RECON_METHODS}
        assert swept == expected, f'checker and sweep disagree: {swept ^ expected}'

    def test_feat_arm_prefix_is_distinct_from_raw(self):
        """feat:wrmsse and wrmsse are different variants and must not collide."""
        assert 'wrmsse' in self.mod.RECON_METHODS
        assert 'wrmsse' in self.mod.FEAT_RECON_METHODS
        assert self.mod.METHOD_DESC['mamba_recon_wrmsse'] != \
               self.mod.METHOD_DESC['mamba_recon_feat_wrmsse']
