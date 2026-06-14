"""
ETS + MinTrace Reconciliation

Strategy
--------
1. Fit Holt-Winters ETS per bottom-level (item × store) series.
2. Aggregate bottom-level forecasts to all hierarchy levels via S.
3. Reconcile with our own MinTrace-WLS implementation
   (avoids hierarchicalforecast API instability across versions).

MinTrace-WLS formula
--------------------
    G = (S' W⁻¹ S)⁻¹ S' W⁻¹          (n_bottom × n_all)
    ỹ_bottom = G ŷ_all                  (bottom-level reconciled forecasts)
    ỹ_all    = S ỹ_bottom               (all levels re-aggregated)

where W = diag(σ²_i) — the diagonal of in-sample per-series forecast error
variance (structural scaling variant of MinTrace).

For numerical stability we use scipy.linalg.lstsq instead of a direct inverse.
"""

import logging
import numpy as np
import pandas as pd
from scipy import linalg
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from tqdm import tqdm
from .base import BaseModel

logger = logging.getLogger(__name__)

# Maximum number of bottom series to fit with ETS (cap for speed)
MAX_SERIES = 5_000


class ETSMinTModel(BaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        self.S_df          = None   # set in fit()
        self._S_arr        = None   # (n_all × n_bottom) dense
        self._bottom_ids   = None
        self._all_ids      = None
        self._base_fc      = None   # (n_bottom × horizon) bottom forecasts
        self._sigma2       = None   # (n_all,)  per-series variance
        self._future_dates = None

    # ─────────────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, S_df: pd.DataFrame = None):
        """
        Fit ETS on every bottom-level series.

        Args
        ----
        train_df : DataFrame with ['unique_id', 'ds', 'y']  (bottom level only)
        S_df     : DataFrame with ['unique_id'] + bottom_ids  (from pipeline)
        """
        if S_df is None:
            raise ValueError("S_df is required for ETS+MinT.")
        self.S_df = S_df

        self._bottom_ids = [c for c in S_df.columns if c != 'unique_id']
        self._all_ids    = S_df['unique_id'].tolist()
        n_bottom = len(self._bottom_ids)
        n_all    = len(self._all_ids)

        # Dense S (n_all × n_bottom)
        self._S_arr = S_df.drop(columns='unique_id').values.astype(np.float64)

        bottom_set = set(train_df['unique_id'].unique())
        logger.info(f"Fitting ETS on {len(bottom_set)} bottom-level series...")

        base_fc   = np.zeros((n_bottom, self.horizon), dtype=np.float64)
        sigma2    = np.zeros(n_bottom, dtype=np.float64)   # in-sample error var

        future_dates_ref = None

        for idx, uid in enumerate(tqdm(self._bottom_ids, desc="ETS fitting")):
            if uid not in bottom_set:
                continue
            series = train_df[train_df['unique_id'] == uid].sort_values('ds')
            y      = series['y'].values.astype(np.float64)

            try:
                model  = ExponentialSmoothing(
                    y, trend='add', seasonal='add',
                    seasonal_periods=7,
                    initialization_method='estimated',
                )
                fitted = model.fit(optimized=True)
                fc     = np.clip(fitted.forecast(self.horizon), 0.0, None)
                resid  = y - fitted.fittedvalues
                sigma2[idx] = float(np.mean(resid ** 2)) + 1e-8   # avoid zero

                if future_dates_ref is None:
                    last = pd.to_datetime(series['ds'].max())
                    future_dates_ref = pd.date_range(
                        start=last + pd.Timedelta(days=1),
                        periods=self.horizon, freq='D',
                    )
            except Exception as exc:
                logger.warning(f"ETS failed for {uid}: {exc!r}  — naive fallback")
                fc          = np.full(self.horizon, float(y[-1]) if len(y) else 0.0)
                sigma2[idx] = float(np.var(np.diff(y))) + 1e-8 if len(y) > 1 else 1.0

            base_fc[idx] = fc

        self._base_fc      = base_fc
        self._future_dates = future_dates_ref

        # ── Aggregate bottom sigma² to all levels via S ──────────────────────
        # For aggregate series, var scales with number of children (conservative).
        # A more rigorous approach is S @ diag(sigma2_bottom) @ S', but the
        # diagonal of that is S^2 @ sigma2_bottom.
        S_sq          = self._S_arr ** 2        # (n_all × n_bottom)
        self._sigma2  = S_sq @ sigma2           # (n_all,) propagated variance

        logger.info("ETS fitting complete.")

    # ─────────────────────────────────────────────────────────────────────────
    def predict(self, test_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Apply MinTrace-WLS reconciliation and return forecasts for ALL series.
        Only bottom-level forecasts are returned (used by the pipeline evaluator).
        """
        if self._base_fc is None:
            raise RuntimeError("Call fit() before predict().")

        logger.info("Reconciling via MinTrace-WLS (structural variances)...")

        S    = self._S_arr         # (n_all × n_bottom)
        fc_b = self._base_fc       # (n_bottom × horizon)

        # Aggregate bottom forecasts to all levels
        fc_all = S @ fc_b          # (n_all × horizon)

        # ── MinTrace-WLS ─────────────────────────────────────────────────────
        # W = diag(sigma2_all),  W_inv = diag(1/sigma2_all)
        w_inv = 1.0 / np.maximum(self._sigma2, 1e-8)   # (n_all,)

        # S' diag(w_inv) S   (n_bottom × n_bottom)
        SW  = S * w_inv[:, None]   # broadcast row-wise scaling of S
        SWS = S.T @ SW             # (n_bottom × n_bottom)
        SWY = SW.T @ fc_all        # (n_bottom × horizon)

        # Solve: (S'WS) G_fc = S'W fc_all  ⟹  G_fc = reconciled bottom
        G_fc, *_ = linalg.lstsq(SWS, SWY)   # (n_bottom × horizon)
        G_fc     = np.clip(G_fc, 0.0, None)

        # Re-aggregate to all levels
        fc_reconciled = S @ G_fc   # (n_all × horizon)

        # ── Format output ─────────────────────────────────────────────────────
        # Return bottom-level reconciled forecasts (row by row for every date)
        rows = []
        bottom_start = len(self._all_ids) - len(self._bottom_ids)
        for i, uid in enumerate(self._bottom_ids):
            row_idx = bottom_start + i
            for j, d in enumerate(self._future_dates):
                rows.append({
                    'series_id':      uid,
                    'date':           d,
                    'point_forecast': float(fc_reconciled[row_idx, j]),
                    'lower':          float(fc_reconciled[row_idx, j]),
                    'upper':          float(fc_reconciled[row_idx, j]),
                })

        return pd.DataFrame(rows)
