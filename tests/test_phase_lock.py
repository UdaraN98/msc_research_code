"""Stride-aliasing arithmetic and the phase fingerprint (paper P1/P4)."""
import numpy as np
import pytest

from m5_baselines.phase_lock import (
    expected_offset, phase_coverage, phase_fingerprint, trained_phases,
)


class TestArithmetic:
    def test_m5_case_reproduces_measured_offset(self):
        """PHASE0_FINDINGS: (1731 - 56) mod 7 = 2, measured exactly."""
        assert expected_offset(7, 7, 56, 1731) == 2

    def test_stride_multiple_of_period_sees_one_phase(self):
        assert trained_phases(7, 7, 56) == [0]
        assert trained_phases(14, 7, 56) == [0]
        assert phase_coverage(7, 7) == pytest.approx(1 / 7)

    def test_coprime_stride_sees_every_phase(self):
        for s in (1, 2, 3, 4, 5, 6, 8):
            assert trained_phases(s, 7, 56) == list(range(7))
            assert expected_offset(s, 7, 56, 1731) == 0

    def test_partial_aliasing(self):
        # hourly data, daily period 24, stride 6: g=6, 4 of 24 phases
        ph = trained_phases(6, 24, 96)
        assert len(ph) == 4 and all(p % 6 == 0 for p in ph)
        assert phase_coverage(6, 24) == pytest.approx(1 / 6)

    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            P = int(rng.integers(2, 30)); s = int(rng.integers(1, 3 * P))
            L = int(rng.integers(1, 5 * P)); start = int(rng.integers(0, P))
            ends = {(start + L + k * s) % P for k in range(5 * P)}
            assert sorted(ends) == trained_phases(s, P, L, start)


class TestFingerprint:
    def _profile(self, n=28, P=7):
        base = np.array([4673, 4088, 3982, 3930, 4690, 5994, 6151], float)
        return np.tile(base, n // P + 1)[:n]

    def test_aligned_forecast_has_zero_shift(self):
        a = self._profile()
        assert phase_fingerprint(a, a * 0.9, 7)['best_shift'] == 0

    @pytest.mark.parametrize('rot', [1, 2, 3, -2])
    def test_rotated_forecast_is_detected(self, rot):
        a = self._profile()
        f = np.roll(a, rot)
        assert phase_fingerprint(a, f, 7)['best_shift'] == -rot

    def test_shape_mismatch_is_loud(self):
        with pytest.raises(ValueError):
            phase_fingerprint(np.ones(28), np.ones(27), 7)
