"""wrmsse_contrast_test (2x2 interaction, seed-mean deltas) and holm_adjust."""
import numpy as np
import pytest

from m5_baselines.evaluation.metrics import compute_wrmsse, scaled_sq_errors, wrmsse_parts
from m5_baselines.evaluation.significance import (holm_adjust, wrmsse_contrast_test,
                                                  wrmsse_delta_test)
from tests.test_wrmsse_delta import _data, _pred


def _four():
    train, test, S, order, levels = _data()
    rng = np.random.default_rng(5)
    preds = []
    for off in (1.0, -0.5, 0.3, 2.0):
        p = _pred(test, {b: off for b in order['bottom']})
        p['point_forecast'] += rng.normal(0, 2, len(p))
        preds.append(p)
    parts = wrmsse_parts(train, test, S, order, levels)
    return train, test, S, order, levels, parts, preds


def test_two_term_contrast_reproduces_delta_test_exactly():
    *_, parts, preds = _four()
    Q1, Q2 = (scaled_sq_errors(parts, p) for p in preds[:2])
    a = wrmsse_delta_test(parts, Q1, Q2, n_boot=300, seed=4)
    b = wrmsse_contrast_test(parts, [Q1, Q2], [1, -1], n_boot=300, seed=4)
    for k in ('delta', 'ci_low', 'ci_high', 'p_value'):
        assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-15)


def test_interaction_point_estimate_is_metric_contrast():
    train, test, S, order, levels, parts, preds = _four()
    w = [compute_wrmsse(train, test, p, S, order, levels)['wrmsse'] for p in preds]
    Qs = [scaled_sq_errors(parts, p) for p in preds]
    r = wrmsse_contrast_test(parts, Qs, [1, -1, -1, 1], n_boot=200)
    assert r['delta'] == pytest.approx(w[0] - w[1] - w[2] + w[3], rel=1e-10)
    assert r['ci_low'] <= r['delta'] <= r['ci_high']


def test_seed_mean_contrast_and_per_term_parts():
    *_, parts, preds = _four()
    Qs = [scaled_sq_errors(parts, p) for p in preds]
    r1 = wrmsse_contrast_test(parts, Qs, [.5, -.5, .5, -.5], n_boot=100)
    r2 = wrmsse_contrast_test([parts] * 4, Qs, [.5, -.5, .5, -.5], n_boot=100)
    assert r1 == r2


def test_mismatched_inputs_are_loud():
    *_, parts, preds = _four()
    Q = scaled_sq_errors(parts, preds[0])
    with pytest.raises(ValueError):
        wrmsse_contrast_test(parts, [Q, Q], [1])
    with pytest.raises(ValueError):
        wrmsse_contrast_test(parts, [Q, Q[:, :-1]], [1, -1])
    with pytest.raises(ValueError):
        wrmsse_contrast_test([parts], [Q, Q], [1, -1])


def test_identical_forecasts_give_zero_and_p_one():
    *_, parts, preds = _four()
    Q = scaled_sq_errors(parts, preds[0])
    r = wrmsse_contrast_test(parts, [Q, Q], [1, -1], n_boot=50)
    assert r['delta'] == 0 and r['p_value'] == 1.0


def test_holm_adjust():
    # sorted p (0.01, 0.02, 0.04) -> 3*0.01, max(.03, 2*.02), max(.04, .04)
    assert holm_adjust([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []
