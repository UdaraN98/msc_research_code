"""Propositions 1 and 2: the horizon conditions and the full covariate design."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from identifiability_check import forecast_effect, n_components, null_space  # noqa: E402

from m5_baselines.models.future_covariates import get_builder  # noqa: E402


def test_component_count_needs_horizon_at_least_g():
    """g components iff H >= g; a shorter horizon leaves untouched phases isolated."""
    for P in range(2, 25):
        for g in (d for d in range(1, P + 1) if P % d == 0):
            for H in range(1, 2 * P + 1):
                want = g if H >= g else H + (g - H) * (P // g)
                assert n_components(P, g, H) == want, (P, g, H)


def test_rotation_can_be_free_when_horizon_is_shorter_than_period():
    sigma = np.array([1., 1., 1., 5., 9., 2., 7.])           # no symmetry over a full period

    def excess(H, origin=1, delta=1):
        h = origin + np.arange(H)
        return np.mean((sigma[(h - delta) % 7] - sigma[h % 7]) ** 2)

    assert excess(2) == 0
    assert all(excess(7, r) > 0 for r in range(7))


@pytest.mark.parametrize('stride,g', [(24, 24), (12, 12), (8, 8), (23, 1), (25, 1)])
def test_hourly_design_has_g_minus_1_extra_free_directions(stride, g):
    hours = pd.DataFrame({'date': pd.date_range('2012-01-01', periods=24 * 250, freq='h')})
    M = get_builder('hourly')(hours).M.astype(float)
    base = len(null_space(M, 1, 56, 24))
    N = null_space(M, stride, 56, 24)
    assert len(N) - base == g - 1
    assert forecast_effect(M, N, stride, 56, 24, 0) < 1e-6
    assert (forecast_effect(M, N, stride, 56, 24, 1) > 1e-3) == (g > 1)
