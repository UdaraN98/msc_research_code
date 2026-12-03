"""
Exact-metric significance for WRMSSE differences (sprint item R2).

The old Diebold-Mariano usage tested bottom-level squared error only, so it
could call a method significantly better while it was much worse on WRMSSE
(trainable `wrmsse` vs bottom-up: DM "better", p=0.0007; WRMSSE 0.87 vs 0.49).
These tests pin the replacement to the metric itself.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from m5_baselines.evaluation.metrics import (
    compute_wrmsse, scaled_sq_errors, wrmsse_from_parts, wrmsse_parts,
)
from m5_baselines.evaluation.significance import (
    diebold_mariano_test, paired_delta_summary, wrmsse_delta_test,
)

N_B, N_TRAIN, H = 10, 120, 28


def _hierarchy(n_b=N_B):
    bottom = [f'b{i}' for i in range(n_b)]
    all_ids = ['T'] + bottom
    S = sparse.csr_matrix(np.vstack([np.ones((1, n_b)), np.eye(n_b)]))
    return S, {'bottom': bottom, 'all': all_ids}, {'Level_1': ['T'], 'Level_2': bottom}


def _data(seed=0):
    rng = np.random.default_rng(seed)
    S, order, levels = _hierarchy()
    dates = pd.date_range('2015-01-01', periods=N_TRAIN + H, freq='D')
    rows = []
    for i, b in enumerate(order['bottom']):
        y = rng.poisson(5 + i, len(dates)).astype(float)
        if i == 0:
            y[:] = 0.0                    # never sold -> RMSSE 0
        if i == 1:
            y[:-H - 1] = 0.0              # one active training day -> RMSSE 0
        rows.append(pd.DataFrame({'id': b, 'date': dates, 'sales': y,
                                  'sell_price': 1.0 + i}))
    df = pd.concat(rows, ignore_index=True)
    cut = dates[N_TRAIN]
    return df[df.date < cut], df[df.date >= cut], S, order, levels


def _pred(test, offsets):
    p = test[['id', 'date', 'sales']].copy()
    p['point_forecast'] = p['sales'] + p['id'].map(offsets).astype(float)
    return p.rename(columns={'id': 'series_id'})[['series_id', 'date', 'point_forecast']]


class TestExactAgreement:
    def test_parts_reproduce_compute_wrmsse(self):
        train, test, S, order, levels = _data()
        rng = np.random.default_rng(1)
        pred = test[['id', 'date']].rename(columns={'id': 'series_id'}).copy()
        pred['point_forecast'] = rng.poisson(6, len(pred)).astype(float)
        ref = compute_wrmsse(train, test, pred, S, order, levels)['wrmsse']
        parts = wrmsse_parts(train, test, S, order, levels)
        got = wrmsse_from_parts(parts, scaled_sq_errors(parts, pred))
        assert got == pytest.approx(ref, rel=1e-12)

    def test_delta_point_estimate_is_metric_difference(self):
        train, test, S, order, levels = _data()
        rng = np.random.default_rng(2)
        p1 = _pred(test, {b: 1.0 for b in order['bottom']})
        p2 = _pred(test, {b: -0.5 for b in order['bottom']})
        # day-varying errors, so the bootstrap distribution is not degenerate
        p1['point_forecast'] += rng.normal(0, 2, len(p1))
        p2['point_forecast'] += rng.normal(0, 2, len(p2))
        parts = wrmsse_parts(train, test, S, order, levels)
        r = wrmsse_delta_test(parts, scaled_sq_errors(parts, p1),
                              scaled_sq_errors(parts, p2), n_boot=200)
        w1 = compute_wrmsse(train, test, p1, S, order, levels)['wrmsse']
        w2 = compute_wrmsse(train, test, p2, S, order, levels)['wrmsse']
        assert r['delta'] == pytest.approx(w1 - w2, rel=1e-10)
        assert r['ci_low'] <= r['delta'] <= r['ci_high']


class TestDisagreementWithBottomLevelDM:
    """Model A: small same-sign bias per series (good bottom, bad total).
    Model B: larger alternating errors that cancel in the total."""

    def _setup(self):
        train, test, S, order, levels = _data()
        bottoms = order['bottom']
        a = _pred(test, {b: 0.8 for b in bottoms})
        b = _pred(test, {s: (1.2 if i % 2 else -1.2) for i, s in enumerate(bottoms)})
        return train, test, S, order, levels, a, b

    def test_old_dm_prefers_a_but_wrmsse_prefers_b(self):
        train, test, S, order, levels, a, b = self._setup()
        # old usage: flattened bottom-level squared errors
        y = test.sort_values(['id', 'date'])['sales'].to_numpy()
        pa = a.sort_values(['series_id', 'date'])['point_forecast'].to_numpy()
        pb = b.sort_values(['series_id', 'date'])['point_forecast'].to_numpy()
        dm, _ = diebold_mariano_test(y, pa, pb, h=H)
        assert dm < 0                                     # "A better"

        parts = wrmsse_parts(train, test, S, order, levels)
        r = wrmsse_delta_test(parts, scaled_sq_errors(parts, a),
                              scaled_sq_errors(parts, b), n_boot=500)
        assert r['delta'] > 0                             # A worse on WRMSSE
        assert r['ci_low'] > 0 and r['p_value'] < 0.05    # and decisively so


class TestPairedSummary:
    def test_all_negative_deltas(self):
        s = paired_delta_summary([-0.01, -0.02, -0.015, -0.01, -0.03, -0.02])
        assert s['n_model1_better'] == 6
        assert s['sign_p'] == pytest.approx(2 / 64)
        assert s['wilcoxon_p'] is not None and s['wilcoxon_p'] < 0.05

    def test_small_n_has_no_wilcoxon(self):
        assert paired_delta_summary([-0.1, 0.2, -0.05])['wilcoxon_p'] is None
