"""ETS+MinT: reconciliation maths and id ordering (artifacts/audit/BASELINE_AUDIT.md).

The June 2026 ETS+MinT run wrote each bottom forecast under the wrong id: the
reconciled matrix's bottom-block rows (sorted by name, like the real S) were
read positionally against S's columns (CSV order).  These tests build a toy
hierarchy with the same property and check every id gets its own forecast.
"""
import numpy as np
import pandas as pd
import pytest

from m5_baselines.models.ets_mint import ETSMinTModel, mint_wls

# Columns in "CSV order" (HOBBIES before FOODS); the leaf rows of S sorted by name.
BOTTOM = ['HOBBIES_1_001_X', 'HOBBIES_1_002_X', 'FOODS_1_001_X', 'FOODS_1_002_X']
LEVEL = {'HOBBIES_1_001_X': 2.0, 'HOBBIES_1_002_X': 5.0,
         'FOODS_1_001_X': 40.0, 'FOODS_1_002_X': 200.0}


def _toy_S_df() -> pd.DataFrame:
    rows = {'Total': [1, 1, 1, 1], 'FOODS': [0, 0, 1, 1], 'HOBBIES': [1, 1, 0, 0]}
    for name in sorted(BOTTOM):                       # sorted leaf block, as in hierarchy.py
        rows[name] = [1.0 if b == name else 0.0 for b in BOTTOM]
    S_df = pd.DataFrame(list(rows.values()), columns=BOTTOM, dtype=float)
    S_df.insert(0, 'unique_id', list(rows.keys()))
    return S_df


def _toy_train(n_days: int = 140, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ds = pd.date_range('2020-01-01', periods=n_days, freq='D')
    week = np.array([0.8, 0.9, 1.0, 1.0, 1.1, 1.4, 1.3])
    out = []
    for uid, lvl in LEVEL.items():
        y = lvl * week[np.arange(n_days) % 7] + rng.normal(0, 0.05 * lvl, n_days)
        out.append(pd.DataFrame({'unique_id': uid, 'ds': ds, 'y': np.clip(y, 0, None)}))
    return pd.concat(out, ignore_index=True)


def _cfg(method):
    return {'forecast': {'horizon': 14},
            'models': {'ets_mint': {'reconciliation': method, 'n_jobs': 1}}}


# ── mint_wls maths ───────────────────────────────────────────────────────────

def test_mint_wls_is_projection_on_coherent_forecasts():
    S = _toy_S_df().drop(columns='unique_id').to_numpy()
    rng = np.random.default_rng(1)
    b = rng.uniform(0, 10, (4, 5))
    out = mint_wls(S, S @ b, rng.uniform(0.5, 3, S.shape[0]))
    np.testing.assert_allclose(out, b, atol=1e-9)


def test_mint_wls_closed_form_and_coherence():
    # total + two leaves, equal weights → OLS: the total's error is split evenly.
    S = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    base = np.array([[12.0], [4.0], [5.0]])           # incoherent by 3
    out = mint_wls(S, base, np.ones(3))
    np.testing.assert_allclose(out[:, 0], [5.0, 6.0])
    rec = S @ out
    np.testing.assert_allclose(rec[0], rec[1] + rec[2])
    # a very noisy total barely moves the leaves
    out = mint_wls(S, base, np.array([1e6, 1.0, 1.0]))
    np.testing.assert_allclose(out[:, 0], [4.0, 5.0], atol=1e-4)


# ── end-to-end id ordering (the June 2026 bug) ───────────────────────────────

@pytest.mark.parametrize('method', ['mint_wls', 'bottom_up'])
def test_forecast_ids_match_their_own_series(method):
    S_df = _toy_S_df()
    m = ETSMinTModel(_cfg(method))
    m.fit(_toy_train(), S_df=S_df)
    pred = m.predict()
    means = pred.groupby('series_id')['point_forecast'].mean()
    assert set(means.index) == set(BOTTOM)
    for uid, lvl in LEVEL.items():
        # weekly factors average to ~1.07; a swapped id would be off by >2x
        assert means[uid] == pytest.approx(1.07 * lvl, rel=0.15), (uid, means.to_dict())


def test_reconciled_forecasts_are_coherent_and_dated_after_train():
    S_df = _toy_S_df()
    S = S_df.drop(columns='unique_id').to_numpy()
    train = _toy_train()
    m = ETSMinTModel(_cfg('mint_wls'))
    m.fit(train, S_df=S_df)
    pred = m.predict()
    wide = pred.pivot(index='series_id', columns='date', values='point_forecast').loc[BOTTOM]
    agg = S @ wide.to_numpy()
    np.testing.assert_allclose(agg[0], agg[1] + agg[2], rtol=1e-10)      # Total = FOODS + HOBBIES
    np.testing.assert_allclose(agg[1], wide.loc[['FOODS_1_001_X', 'FOODS_1_002_X']].sum().values)
    assert wide.columns[0] == train['ds'].max() + pd.Timedelta(days=1)
    assert wide.shape[1] == 14


def test_aggregates_get_their_own_base_forecasts():
    """MinT must see independent aggregate forecasts, else it is bottom-up."""
    S_df = _toy_S_df()
    S = S_df.drop(columns='unique_id').to_numpy()
    m = ETSMinTModel(_cfg('mint_wls'))
    m.fit(_toy_train(), S_df=S_df)
    leaves = slice(3, None)
    assert not np.allclose(m._base_all[:3], S[:3] @ m._base_bottom)
    # leaf rows of base_all are the bottom fits in S-row (sorted) order
    cols = S[leaves].argmax(axis=1)
    np.testing.assert_allclose(m._base_all[leaves], m._base_bottom[cols])
