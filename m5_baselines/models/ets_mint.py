"""
ETS + MinTrace Reconciliation

Strategy
--------
1. Fit Holt-Winters ETS (additive trend + additive weekly season) on every
   bottom-level (item × store) series AND on every distinct aggregate series
   of the hierarchy, so every row of S has its own base forecast ŷ_i and
   in-sample residual variance σ²_i.
2. Reconcile with our own MinTrace-WLS implementation
   (avoids hierarchicalforecast API instability across versions).

MinTrace-WLS formula
--------------------
    G = (S' W⁻¹ S)⁻¹ S' W⁻¹          (n_bottom × n_all)
    ỹ_bottom = G ŷ_all                  (bottom-level reconciled forecasts)
    ỹ_all    = S ỹ_bottom               (all levels re-aggregated)

where W = diag(σ²_i), the in-sample one-step residual variance of each
series' own ETS fit (the "WLS-var" variant of MinTrace, Wickramasuriya et al.
2019).  `reconciliation: bottom_up` in the config skips the aggregate fits and
returns the bottom ETS forecasts unchanged.

Audit notes (artifacts/audit/BASELINE_AUDIT.md)
-----------------------------------------------
* The June 2026 version wrote row `n_all - n_bottom + i` of the reconciled
  matrix under the id `bottom_ids[i]`.  The Level-12 rows of S are sorted by
  (item_id, store_id) while S's columns follow the sales CSV order, so every
  bottom forecast was written under the wrong item.  The store total is
  permutation-invariant (Level 1 RMSSE 0.49 looked fine) while categories and
  departments were scrambled (RMSSE ≈ 4.1-4.3).  Bottom forecasts are now
  read from the reconciled bottom vector, which is in S column order.
* The June version also aggregated the bottom forecasts through S and
  reconciled those.  Bottom-up forecasts are already coherent, so MinT
  returned them unchanged: the model was bottom-up ETS.  Aggregate series now
  get their own ETS base forecasts.

For numerical stability we use scipy.linalg.solve / lstsq instead of an inverse.
"""

import logging
import os
import warnings

import numpy as np
import pandas as pd
from scipy import linalg
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from .base import BaseModel

logger = logging.getLogger(__name__)

RECONCILIATION_METHODS = ('mint_wls', 'bottom_up')


def fit_ets(y: np.ndarray, horizon: int) -> tuple[np.ndarray, float]:
    """Holt-Winters ETS(A,A,A) with weekly season → (forecast ≥ 0, in-sample σ²).

    Falls back to a naive (last value) forecast if statsmodels fails or the
    series is too short for a seasonal fit.
    """
    y = np.asarray(y, dtype=np.float64)
    try:
        if len(y) < 2 * 7 + 2:
            raise ValueError(f'series too short for seasonal ETS ({len(y)} obs)')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fitted = ExponentialSmoothing(
                y, trend='add', seasonal='add', seasonal_periods=7,
                initialization_method='estimated',
            ).fit(optimized=True)
        fc = np.asarray(fitted.forecast(horizon), dtype=np.float64)
        resid = y - fitted.fittedvalues
        sigma2 = float(np.mean(resid ** 2)) + 1e-8
        if not np.all(np.isfinite(fc)) or not np.isfinite(sigma2):
            raise ValueError('non-finite ETS output')
    except Exception as exc:  # noqa: BLE001 - any fit failure → naive
        logger.debug(f'ETS failed ({exc!r}) — naive fallback')
        fc = np.full(horizon, float(y[-1]) if len(y) else 0.0)
        sigma2 = float(np.var(np.diff(y))) + 1e-8 if len(y) > 1 else 1.0
    return np.clip(fc, 0.0, None), sigma2


def mint_wls(S: np.ndarray, base_all: np.ndarray, sigma2_all: np.ndarray) -> np.ndarray:
    """MinTrace-WLS reconciled BOTTOM forecasts, in S column order.

    S          : (n_all × n_bottom) summing matrix
    base_all   : (n_all × horizon) base forecasts, in S row order
    sigma2_all : (n_all,) diagonal of W

    Returns (n_bottom × horizon).  S @ result is coherent by construction.
    """
    w_inv = 1.0 / np.maximum(np.asarray(sigma2_all, dtype=np.float64), 1e-8)
    SW = S * w_inv[:, None]          # W⁻¹ S
    SWS = S.T @ SW                   # S' W⁻¹ S   (n_bottom × n_bottom)
    SWY = SW.T @ base_all            # S' W⁻¹ ŷ   (n_bottom × horizon)
    try:
        return linalg.solve(SWS, SWY, assume_a='pos')
    except linalg.LinAlgError:
        return linalg.lstsq(SWS, SWY)[0]


class ETSMinTModel(BaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('ets_mint', {}) or {}
        self.reconciliation = cfg.get('reconciliation', 'mint_wls')
        if self.reconciliation not in RECONCILIATION_METHODS:
            raise ValueError(f'unknown reconciliation {self.reconciliation!r}; '
                             f'expected one of {RECONCILIATION_METHODS}')
        self.n_jobs = int(cfg.get('n_jobs', min(8, os.cpu_count() or 1)))
        self.S_df          = None   # set in fit()
        self._S_arr        = None   # (n_all × n_bottom) dense
        self._bottom_ids   = None
        self._all_ids      = None
        self._base_all     = None   # (n_all × horizon) base forecasts (S row order)
        self._sigma2       = None   # (n_all,)  per-series in-sample variance
        self._recon_bottom = None   # (n_bottom × horizon) reconciled, S column order
        self._future_dates = None

    # ─────────────────────────────────────────────────────────────────────────
    def _fit_many(self, ys: list) -> list:
        if self.n_jobs > 1 and len(ys) > 1:
            from joblib import Parallel, delayed
            return Parallel(n_jobs=self.n_jobs, batch_size=16)(
                delayed(fit_ets)(y, self.horizon) for y in ys)
        return [fit_ets(y, self.horizon) for y in ys]

    def fit(self, train_df: pd.DataFrame, S_df: pd.DataFrame = None):
        """
        Fit ETS on every bottom series and (for mint_wls) every aggregate row of S.

        Args
        ----
        train_df : DataFrame with ['unique_id', 'ds', 'y']  (bottom level only)
        S_df     : DataFrame with ['unique_id'] + bottom_ids  (rows = S rows,
                   columns = S columns, as built by run_pipeline)
        """
        if S_df is None:
            raise ValueError("S_df is required for ETS+MinT.")
        self.S_df = S_df

        self._bottom_ids = [c for c in S_df.columns if c != 'unique_id']
        self._all_ids    = S_df['unique_id'].tolist()
        n_bottom = len(self._bottom_ids)
        self._S_arr = S_df.drop(columns='unique_id').values.astype(np.float64)

        train_df = train_df.sort_values(['unique_id', 'ds'])
        last = pd.to_datetime(train_df['ds']).max()
        self._future_dates = pd.date_range(last + pd.Timedelta(days=1),
                                           periods=self.horizon, freq='D')

        # ── Bottom fits (each series over its own observed history) ──────────
        groups = {uid: g['y'].to_numpy(np.float64)
                  for uid, g in train_df.groupby('unique_id', sort=False)}
        present = [i for i, uid in enumerate(self._bottom_ids) if uid in groups]
        logger.info(f"Fitting ETS on {len(present)}/{n_bottom} bottom-level series "
                    f"(n_jobs={self.n_jobs})...")
        base_b = np.zeros((n_bottom, self.horizon))
        sig_b  = np.ones(n_bottom)
        for i, (fc, s2) in zip(present, self._fit_many(
                [groups[self._bottom_ids[i]] for i in present])):
            base_b[i], sig_b[i] = fc, s2

        # ── Aggregate fits ───────────────────────────────────────────────────
        n_all = len(self._all_ids)
        base_all = np.zeros((n_all, self.horizon))
        sigma2   = np.ones(n_all)
        nnz = (self._S_arr != 0).sum(axis=1)
        single = np.flatnonzero(nnz == 1)                 # rows that ARE a bottom series
        cols = self._S_arr[single].argmax(axis=1)
        base_all[single], sigma2[single] = base_b[cols], sig_b[cols]

        if self.reconciliation == 'mint_wls':
            agg = np.flatnonzero(nnz > 1)
            wide = (train_df.pivot_table(index='unique_id', columns='ds', values='y',
                                         aggfunc='sum', fill_value=0.0)
                    .reindex(index=self._bottom_ids, fill_value=0.0))
            Y_agg = self._S_arr[agg] @ wide.to_numpy(np.float64)
            ys = []
            for row in Y_agg:                              # drop pre-launch zeros
                nz = np.flatnonzero(row > 0)
                ys.append(row[nz[0]:] if nz.size else row[-1:])
            logger.info(f"Fitting ETS on {len(agg)} aggregate series...")
            for r, (fc, s2) in zip(agg, self._fit_many(ys)):
                base_all[r], sigma2[r] = fc, s2

        self._base_all = base_all
        self._sigma2   = sigma2
        self._base_bottom = base_b
        logger.info("ETS fitting complete.")

    # ─────────────────────────────────────────────────────────────────────────
    def reconcile(self) -> np.ndarray:
        """Reconciled bottom forecasts (n_bottom × horizon), S column order."""
        if self.reconciliation == 'bottom_up':
            return self._base_bottom.copy()
        logger.info("Reconciling via MinTrace-WLS (in-sample residual variances)...")
        return np.clip(mint_wls(self._S_arr, self._base_all, self._sigma2), 0.0, None)

    def predict(self, test_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Return reconciled BOTTOM-level forecasts (the evaluator aggregates via S).
        """
        if self._base_all is None:
            raise RuntimeError("Call fit() before predict().")
        recon = self.reconcile()
        self._recon_bottom = recon

        # recon[i] belongs to S column i, i.e. self._bottom_ids[i].  Do NOT index
        # the re-aggregated matrix by row position: S's bottom-block rows are
        # sorted by name, its columns are not (the June 2026 ordering bug).
        n_b, h = recon.shape
        vals = recon.reshape(-1)
        return pd.DataFrame({
            'series_id':      np.repeat(np.asarray(self._bottom_ids, dtype=object), h),
            'date':           np.tile(self._future_dates.values, n_b),
            'point_forecast': vals,
            'lower':          vals,
            'upper':          vals,
        })
