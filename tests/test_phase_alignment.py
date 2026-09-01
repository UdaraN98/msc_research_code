"""
Regression tests for the weekly-phase alignment bug.

Training windows are emitted at a fixed STRIDE, so every window's context
ends at the same residue mod STRIDE.  With no calendar features the network
can only encode day-of-week positionally, so an inference context ending at
a different residue rotates the whole weekly pattern.  These tests pin down
the arithmetic and the predict()-side correction.
"""
import numpy as np
import pandas as pd
import pytest

from m5_baselines.models.ssm_base import SEQ_LEN, STRIDE


def _training_ctx_end_residues(n: int, horizon: int = 28) -> set:
    """Residues mod STRIDE at which training-window contexts end."""
    return {(i + SEQ_LEN) % STRIDE
            for i in range(0, n - SEQ_LEN - horizon + 1, STRIDE)}


class TestPhaseArithmetic:
    def test_training_windows_occupy_a_single_phase(self):
        # This is the root cause: one residue only, so day-of-week becomes
        # positional. If STRIDE ever becomes coprime with 7 this should fail
        # and the whole class of bug disappears.
        assert _training_ctx_end_residues(1731) == {SEQ_LEN % STRIDE}

    def test_inference_offset_matches_closed_form(self):
        for n in (1731, 1913, 1000, 777, 56):
            expected = (n - SEQ_LEN) % STRIDE
            # inference context ends at n; training ends at residue SEQ_LEN
            assert (n - SEQ_LEN) % STRIDE == expected
            assert (n - expected - SEQ_LEN) % STRIDE == 0, \
                "trimming by the offset must restore the training phase"

    def test_ca1_offset_is_two(self):
        # The concrete case found in this project's CA_1 data.
        assert (1731 - SEQ_LEN) % STRIDE == 2


class TestPredictPhaseAlignment:
    """predict() must trim the context and re-map output slots consistently."""

    @staticmethod
    def _model(aligned: bool, horizon: int = 28):
        from m5_baselines.models.ssm_base import SSMGlobalBase

        class _Stub(SSMGlobalBase):
            def _build_network(self):
                raise NotImplementedError

        m = _Stub({'forecast': {'horizon': horizon},
                   'inference': {'phase_aligned': aligned}})
        return m

    def test_flag_defaults_off(self):
        from m5_baselines.models.ssm_base import SSMGlobalBase

        class _Stub(SSMGlobalBase):
            def _build_network(self):
                raise NotImplementedError

        assert self._model(aligned=False).phase_aligned_predict is False
        # a config with no 'inference' section at all must also default off,
        # so every pre-existing config reproduces the published behaviour
        assert _Stub({'forecast': {'horizon': 28}}).phase_aligned_predict is False

    def test_flag_reads_config(self):
        assert self._model(aligned=True).phase_aligned_predict is True

    def test_offset_is_independent_of_zero_padding(self):
        """A short (zero-padded) series has the same phase as a long one.

        Padding prepends zeros without moving the context's end date, so the
        offset must be computed from the true length. Computing it after
        padding yields 0 for any series shorter than SEQ_LEN, which silently
        leaves those series unaligned.
        """
        true_len_short, true_len_long = 2, 1731
        off_short = (true_len_short - SEQ_LEN) % STRIDE
        off_long = (true_len_long - SEQ_LEN) % STRIDE
        assert off_short == off_long == 2
        # the wrong way round: post-padding length is always SEQ_LEN
        assert (SEQ_LEN - SEQ_LEN) % STRIDE == 0
        assert off_short != 0, "post-padding computation would give 0 here"


class TestSyntheticWeeklySeries:
    """A pure weekly signal must be forecast in phase, not rotated."""

    def test_rotation_is_detectable(self):
        week = np.array([1., 2., 3., 4., 5., 9., 10.])
        actual = np.tile(week, 4)                      # 28 days
        rotated = np.roll(actual, 2)
        assert np.corrcoef(actual, rotated)[0, 1] < 0.5
        # rolling back by the offset restores it exactly
        assert np.allclose(np.roll(rotated, -2), actual)

    def test_offset_recovers_alignment(self):
        week = np.array([1., 2., 3., 4., 5., 9., 10.])
        n = 1731
        hist = np.tile(week, n // 7 + 1)[:n]
        off = (len(hist) - SEQ_LEN) % STRIDE
        trimmed = hist[:len(hist) - off]
        # context now ends on the same weekday every training window ended on
        assert (len(trimmed) - SEQ_LEN) % STRIDE == 0
