"""
`wrmsse` and `levelwise_wls` are the same loss on this data.

    WRMSSESurrogateLoss :  (mse / d^2).mean()
    LevelWiseWLSLoss    :  (w * sq_err).mean(),  w = (1/d^2).clamp(max=1e4)

They differ only where 1/d^2 exceeds the clip. On CA_1 that never happens, so
the two are an aliased pair: identical objectives under two names. The
published ablation nevertheless reports them 28% apart (0.9038 vs 1.16415),
which is a provenance artefact — those rows were written before the committed
code existed. See RECONCILIATION_RESULTS.md.

These tests pin the aliasing so it cannot be mistaken for a method difference
again, and would fail loudly if the clip ever started to bite (e.g. on a
different subset), which is precisely when the two WOULD diverge.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from m5_baselines.models.reconciliation_losses import (
    LevelWiseWLSLoss, WRMSSESurrogateLoss, compute_level_stats,
)

PROC = Path(__file__).resolve().parent.parent / 'data' / 'processed'
HAS_DATA = (PROC / 'S_matrix.npz').exists() and (PROC / 'features.parquet').exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason='processed M5 data not present')


def _synthetic(n_all=40, n_bottom=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = [np.ones(n_bottom)]
    for i in range(0, n_bottom, 5):
        r = np.zeros(n_bottom); r[i:i + 5] = 1.0
        rows.append(r)
    while len(rows) < n_all - n_bottom:
        rows.append(np.zeros(n_bottom))
    S = np.vstack(rows[:n_all - n_bottom] + list(np.eye(n_bottom)))
    return torch.tensor(S, dtype=torch.float32), rng


class TestAliasingOnSyntheticData:
    def test_identical_when_clip_inactive(self):
        S_t, rng = _synthetic()
        n_all = S_t.shape[0]
        # d^2 comfortably above 1/1e4, so the clip never activates
        d2 = torch.tensor(rng.uniform(0.05, 5.0, n_all), dtype=torch.float32)
        w = (1.0 / d2).clamp(max=1e4)
        assert float((1.0 / d2).max()) < 1e4, 'clip must be inactive for this test'

        levels = [torch.arange(0, n_all // 2), torch.arange(n_all // 2, n_all)]
        a = WRMSSESurrogateLoss(S_t, levels, d2)
        b = LevelWiseWLSLoss(S_t, levels, w)

        pred = torch.tensor(rng.random((S_t.shape[1], 6)), dtype=torch.float32)
        true = torch.tensor(rng.random((S_t.shape[1], 6)), dtype=torch.float32)
        assert torch.allclose(a(pred, true), b(pred, true), atol=1e-7)

    def test_diverge_when_clip_active(self):
        """The one regime where they are genuinely different objectives."""
        S_t, rng = _synthetic(seed=1)
        n_all = S_t.shape[0]
        d2 = torch.full((n_all,), 1e-6)         # 1/d^2 = 1e6, far above the clip
        w = (1.0 / d2).clamp(max=1e4)
        assert float((1.0 / d2).max()) > 1e4

        levels = [torch.arange(n_all)]
        a = WRMSSESurrogateLoss(S_t, levels, d2)
        b = LevelWiseWLSLoss(S_t, levels, w)
        pred = torch.tensor(rng.random((S_t.shape[1], 3)), dtype=torch.float32)
        true = torch.tensor(rng.random((S_t.shape[1], 3)), dtype=torch.float32)
        assert not torch.allclose(a(pred, true), b(pred, true))


@needs_data
class TestAliasingOnRealData:
    """The claim that matters for the paper: aliased on the ACTUAL d^2 vector."""

    @staticmethod
    def _stats():
        import pandas as pd
        S = sparse.load_npz(PROC / 'S_matrix.npz')
        order = json.load(open(PROC / 'series_ordering.json'))
        lv = json.load(open(PROC / 'hierarchy_levels.json'))
        f = pd.read_parquet(PROC / 'features.parquet',
                            columns=['id', 'date', 'd_int', 'sales'])
        f['date'] = pd.to_datetime(f['date'])
        mx = int(f['d_int'].max())
        train = f[~f['d_int'].isin(range(mx - 55, mx + 1))]
        piv = (train.pivot_table(index='id', columns='date', values='sales',
                                 fill_value=0.0).reindex(order['bottom']))
        all_mat = (S @ piv.to_numpy().astype(np.float64)).astype(np.float32)
        levels, stats = compute_level_stats(all_mat, lv, order['all'], device='cpu')
        return S, levels, stats

    def test_clip_never_activates_on_ca1(self):
        _, _, stats = self._stats()
        d2 = stats['denominators_sq']
        inv = 1.0 / d2.clamp(min=1e-8)
        n_clipped = int((inv > 1e4).sum())
        assert n_clipped == 0, f'{n_clipped} series clipped — the losses would diverge'
        assert float((stats['wls_weights'] - inv).abs().max()) == 0.0

    def test_losses_identical_on_real_d2(self):
        S, levels, stats = self._stats()
        S_t = torch.tensor(S.toarray().astype(np.float32))
        a = WRMSSESurrogateLoss(S_t, levels, stats['denominators_sq'])
        b = LevelWiseWLSLoss(S_t, levels, stats['wls_weights'])

        g = torch.Generator().manual_seed(0)
        n_bottom = S_t.shape[1]
        pred = torch.rand(n_bottom, 28, generator=g) * 5
        true = torch.rand(n_bottom, 28, generator=g) * 5
        la, lb = a(pred, true), b(pred, true)
        assert torch.allclose(la, lb, atol=1e-6), \
            f'aliased losses differ: {float(la):.8f} vs {float(lb):.8f}'
