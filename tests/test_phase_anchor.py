"""Window anchoring in the stride-aliasing detector: 'start' (this repo) vs
'end' (Darts-style samplers that count windows back from the series end)."""
from math import gcd

import numpy as np
import pandas as pd
import pytest

from m5_baselines.phase_lock import (aggregate_totals, expected_offset,
                                     phase_fingerprint, shift_matches_offset,
                                     trained_phases)


def start_anchored_ends(T, L, H, s, start=0):
    """Context ends of `for i in range(start, T - L - H + 1, s)` (ssm_base)."""
    return [i + L for i in range(start, T - L - H + 1, s)]


def end_anchored_ends(T, L, H, s, start=0):
    """Context ends of a sampler counting back from the series end (Darts):
    window k's target is [T - H - k*s, T - k*s), context ends at its start."""
    ends, k = [], 0
    while T - H - k * s - L >= start:
        ends.append(T - H - k * s)
        k += 1
    return ends


def brute_offset(inference_end, phases, P):
    """Smallest r >= 0 that moves the inference context end onto a trained phase."""
    return next(r for r in range(P) if (inference_end - r) % P in phases)


class TestDefaultUnchanged:
    def test_start_is_default(self):
        for args in [(7, 7, 56), (5, 7, 56), (6, 24, 96, 3)]:
            assert trained_phases(*args) == trained_phases(*args, anchor='start')
        assert expected_offset(7, 7, 56, 1731) == expected_offset(
            7, 7, 56, 1731, anchor='start') == 2

    def test_bad_anchor_and_missing_end_are_loud(self):
        with pytest.raises(ValueError):
            trained_phases(7, 7, 56, anchor='middle')
        with pytest.raises(ValueError):
            trained_phases(7, 7, 56, anchor='end')
        with pytest.raises(ValueError):
            expected_offset(7, 7, 56, 100, anchor='end')


class TestBruteForce:
    @pytest.mark.parametrize('anchor', ['start', 'end'])
    def test_phase_set_and_offset_match_enumeration(self, anchor):
        rng = np.random.default_rng(1)
        for _ in range(300):
            P = int(rng.integers(2, 30)); s = int(rng.integers(1, 3 * P))
            L = int(rng.integers(1, 5 * P)); H = int(rng.integers(0, 3 * P))
            start = int(rng.integers(0, P))
            # long enough for every residue class to be visited
            T = start + L + H + s * (P + int(rng.integers(0, 3 * P)))
            gen = start_anchored_ends if anchor == 'start' else end_anchored_ends
            phases = {e % P for e in gen(T, L, H, s, start)}
            kw = dict(anchor=anchor, series_end=T, horizon=H)
            assert sorted(phases) == trained_phases(s, P, L, start, **kw)
            inf = T + int(rng.integers(-2 * P, 3 * P))
            off = expected_offset(s, P, L, inf, start, **kw)
            assert 0 <= off < gcd(s, P)
            assert off == brute_offset(inf, phases, P)

    def test_end_anchor_ignores_context_length(self):
        for L in (1, 13, 56, 100):
            assert trained_phases(7, 7, L, anchor='end', series_end=1647, horizon=28) \
                == trained_phases(7, 7, 56, anchor='end', series_end=1647, horizon=28)


class TestAnchorsDisagree:
    """Same M5 O1 geometry, two samplers: 1647 train rows, 28 val, H = 28."""

    def test_start_anchor_reproduces_measured_offset(self):
        assert expected_offset(7, 7, 56, 1647 + 28) == 2

    def test_end_anchor_is_aligned_here(self):
        # windows counted back from the train end; inference after val (+28)
        assert expected_offset(7, 7, 56, 1675, anchor='end',
                               series_end=1647, horizon=28) == 0

    def test_end_anchor_corollaries(self):
        kw = dict(anchor='end', series_end=1000)
        assert expected_offset(7, 7, 56, 1000, horizon=28, **kw) == 0   # H mod 7
        assert expected_offset(7, 7, 56, 1000, horizon=30, **kw) == 2
        assert expected_offset(7, 7, 56, 1003, horizon=28, **kw) == 3   # D = 3
        assert expected_offset(5, 7, 56, 1003, horizon=30, **kw) == 0   # coprime


class TestPositionalModelFingerprint:
    """A model that encodes the weekly cycle by output position alone, trained
    with stride = period, predicts slot j as the profile at (trained phase + j).
    Its fingerprint must equal -expected_offset, for either anchoring."""

    @pytest.mark.parametrize('anchor', ['start', 'end'])
    def test_fingerprint_equals_minus_offset(self, anchor):
        rng = np.random.default_rng(3)
        P, H = 7, 28
        profile = np.array([4673, 4088, 3982, 3930, 4690, 5994, 6151], float)
        for _ in range(50):
            L = int(rng.integers(7, 80)); T = int(rng.integers(300, 400))
            inf = T + int(rng.integers(0, 40))
            kw = dict(anchor=anchor, series_end=T, horizon=H)
            (phi,) = trained_phases(P, P, L, **kw)
            truth = profile[(inf + np.arange(H)) % P]
            fc = profile[(phi + np.arange(H)) % P]
            off = expected_offset(P, P, L, inf, **kw)
            fp = phase_fingerprint(truth, fc, P)
            assert shift_matches_offset(fp['best_shift'], off, P)
            assert (fp['best_shift'] == 0) == (off == 0)


class TestHelpers:
    def test_shift_matches_offset(self):
        assert shift_matches_offset(-2, 2, 7)
        assert shift_matches_offset(5, 2, 7)
        assert not shift_matches_offset(-3, 2, 7)
        assert shift_matches_offset(0, 0, 7)

    def test_aggregate_totals_uses_shared_rows_only(self):
        d = pd.date_range('2020-01-01', periods=3)
        fc = pd.DataFrame({'series_id': ['a'] * 3 + ['b'] * 3, 'date': list(d) * 2,
                           'point_forecast': [1., 2, 3, 10, 20, 30]})
        ac = pd.DataFrame({'id': ['a'] * 4 + ['c'], 'date': list(d) + [d[-1] + pd.Timedelta('1D'), d[0]],
                           'sales': [5., 6, 7, 8, 9]})
        dates, a, f = aggregate_totals(fc, ac)
        assert list(dates) == list(d)
        assert a.tolist() == [5, 6, 7] and f.tolist() == [1, 2, 3]

    def test_aggregate_totals_disjoint_is_loud(self):
        fc = pd.DataFrame({'series_id': ['a'], 'date': ['2020-01-01'], 'point_forecast': [1.]})
        ac = pd.DataFrame({'id': ['b'], 'date': ['2020-01-01'], 'sales': [1.]})
        with pytest.raises(ValueError):
            aggregate_totals(fc, ac)
