"""
N-BEATS-I / N-HiTS Model

Tries to use the interpretable N-BEATS stack (trend + seasonality) first.
Falls back to N-HiTS if the installed neuralforecast version does not support
the interpretable NBEATS parameters (API changed between v2 and v3).

N-HiTS (Neural Hierarchical Interpolation for Time Series) was itself a top-3
M5 solution in the neural category and is well-maintained in neuralforecast 3.x.
"""

import logging
import numpy as np
import pandas as pd
from .base import BaseModel

logger = logging.getLogger(__name__)


class NBEATSModel(BaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('nbeats', {})
        self.epochs     = cfg.get('epochs', 10)
        self.batch_size = cfg.get('batch_size', 128)
        self.lr         = cfg.get('learning_rate', 0.001)
        self.nf         = None
        self._model_name = None

    # ──────────────────────────────────────────────────────────────────────────
    def _build_model(self):
        """
        Build the best available neural forecasting model.
        Priority: NBEATS-Interpretable → NBEATS-generic → NHITS
        """
        from neuralforecast import NeuralForecast

        common = dict(
            h                     = self.horizon,
            input_size            = self.horizon * 2,
            max_steps             = self.epochs,
            batch_size            = self.batch_size,
            learning_rate         = self.lr,
            random_seed           = self.config.get('seed', 42),
            scaler_type           = 'robust',
            start_padding_enabled = True,   # allow series shorter than input_size
        )

        # 1. Try interpretable NBEATS (trend + seasonality stacks)
        try:
            from neuralforecast.models import NBEATS
            model = NBEATS(
                stack_types   = ['trend', 'seasonality'],
                n_polynomials = 3,
                n_harmonics   = 3,
                **common
            )
            self._model_name = 'NBEATS-I'
            logger.info("Using interpretable N-BEATS (trend+seasonality stacks).")
            return NeuralForecast(models=[model], freq='D')
        except TypeError:
            logger.warning("Interpretable NBEATS params not supported — trying generic NBEATS.")

        # 2. Try generic NBEATS
        try:
            from neuralforecast.models import NBEATS
            model = NBEATS(**common)
            self._model_name = 'NBEATS'
            logger.info("Using generic N-BEATS.")
            return NeuralForecast(models=[model], freq='D')
        except Exception as exc:
            logger.warning(f"Generic NBEATS failed ({exc!r}) — falling back to NHITS.")

        # 3. Fall back to N-HiTS (top-M5-performer, neuralforecast 3.x)
        from neuralforecast.models import NHITS
        model = NHITS(
            n_stacks          = 3,
            n_freq_downsample = [2, 1, 1],
            **common
        )
        self._model_name = 'NHITS'
        logger.info("Using N-HiTS as N-BEATS fallback.")
        return NeuralForecast(models=[model], freq='D')

    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        Args
        ----
        train_df : DataFrame['unique_id', 'ds', 'y']   (train period only)
        val_df   : optional DataFrame with same schema  (validation period)

        NeuralForecast forecasts h steps ahead from the END of the data it
        receives.  We therefore concat train+val so that predict() covers
        the test period.  val_size=horizon keeps the val window as the
        early-stopping set.
        """
        logger.info("Initialising neural forecasting model...")
        self.nf = self._build_model()

        if val_df is not None:
            fit_df   = pd.concat([train_df, val_df]).sort_values(['unique_id', 'ds'])
            val_size = int(val_df['ds'].nunique())
        else:
            fit_df   = train_df
            val_size = 0

        # Drop series too short to survive val_size removal (need ≥ val_size+1 rows).
        # New items released in the last few days of the val window can have only
        # 1–2 timestamps; neuralforecast rejects them even with start_padding_enabled.
        min_len = val_size + 1
        counts  = fit_df.groupby('unique_id')['ds'].count()
        keep    = counts[counts >= min_len].index
        dropped = len(counts) - len(keep)
        if dropped > 0:
            logger.info(f"Dropping {dropped} series with < {min_len} timestamps "
                        f"(new items with too little history).")
            fit_df = fit_df[fit_df['unique_id'].isin(keep)]

        logger.info(f"Fitting {self._model_name} (val_size={val_size}, "
                    f"series={fit_df['unique_id'].nunique()}, rows={len(fit_df):,})...")
        self.nf.fit(df=fit_df, val_size=val_size)
        logger.info(f"{self._model_name} training complete.")

    # ──────────────────────────────────────────────────────────────────────────
    def predict(self, test_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Generate point forecasts for the next `horizon` steps.
        NeuralForecast handles the future-date index automatically.
        """
        logger.info(f"Generating {self._model_name} predictions...")
        preds = self.nf.predict().reset_index(drop=True)

        # Locate forecast column (first non-id column)
        non_id_cols = [c for c in preds.columns if c not in ('unique_id', 'ds')]
        if not non_id_cols:
            raise RuntimeError("NeuralForecast produced no forecast columns.")
        fc_col = non_id_cols[0]

        forecasts = np.clip(preds[fc_col].values, 0.0, None)

        return pd.DataFrame({
            'series_id':      preds['unique_id'],
            'date':           preds['ds'],
            'point_forecast': forecasts,
            'lower':          forecasts,
            'upper':          forecasts,
        })
