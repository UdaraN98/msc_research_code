"""
N-BEATS-I / N-HiTS Model

Tries to use the interpretable N-BEATS stack (trend + seasonality) first.
Falls back to N-HiTS if the installed neuralforecast version does not support
the interpretable NBEATS parameters (API changed between v2 and v3).

N-HiTS (Neural Hierarchical Interpolation for Time Series) was itself a top-3
M5 solution in the neural category and is well-maintained in neuralforecast 3.x.

Config (models.nbeats)
----------------------
  max_steps        gradient steps.  The legacy key `epochs` is read as
                   max_steps for backward compatibility: the June 2026 run's
                   `epochs: 15` was 15 optimiser steps, not 15 epochs.
  loss             'mae' (neuralforecast default, legacy) | 'mse'.
                   MAE trains a per-window conditional MEDIAN; on M5's
                   intermittent bottom series the median is ~0, so summed
                   bottom forecasts under-shoot every aggregate (June run:
                   store total at 72% of actual volume).  See
                   artifacts/audit/BASELINE_AUDIT.md.
  scaler_type      'robust' (legacy) | 'standard' | 'identity' | ...
  early_stop_patience_steps   -1 (off, legacy) or N validation checks
  val_check_steps  validate every N steps (neuralforecast default 100)
  input_size_mult  input_size = mult × horizon (default 2)
  windows_batch_size          neuralforecast default 1024
  accelerator      Lightning accelerator; 'cpu' forces CPU (no MPS)
  progress_bar     False silences the Lightning progress bar / model summary
  default_root_dir where Lightning writes lightning_logs/ (default: cwd)
"""

import logging
import numpy as np
import pandas as pd
from .base import BaseModel

logger = logging.getLogger(__name__)

LOSSES = ('mae', 'mse')


def _make_loss(name: str):
    from neuralforecast.losses.pytorch import MAE, MSE
    name = name.lower()
    if name not in LOSSES:
        raise ValueError(f'unknown nbeats loss {name!r}; expected one of {LOSSES}')
    return MAE() if name == 'mae' else MSE()


def fallback_forecasts(fit_df: pd.DataFrame, ids, future_dates) -> pd.DataFrame:
    """Mean-of-history forecasts for series the network could not be fitted on.

    These are new items with fewer than val_size+1 observations.  Leaving them
    out made the evaluator score them as all-zero forecasts.
    """
    ids = list(ids)
    if not ids:
        return pd.DataFrame(columns=['unique_id', 'ds', 'fc'])
    means = fit_df[fit_df['unique_id'].isin(ids)].groupby('unique_id')['y'].mean()
    future_dates = pd.DatetimeIndex(future_dates)
    return pd.DataFrame({
        'unique_id': np.repeat(ids, len(future_dates)),
        'ds': np.tile(future_dates.values, len(ids)),
        'fc': np.repeat(means.reindex(ids).fillna(0.0).to_numpy(), len(future_dates)),
    })


class NBEATSModel(BaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get('models', {}).get('nbeats', {}) or {}
        self.max_steps  = int(cfg.get('max_steps', cfg.get('epochs', 10)))
        self.batch_size = cfg.get('batch_size', 128)
        self.lr         = cfg.get('learning_rate', 0.001)
        self.loss       = str(cfg.get('loss', 'mae')).lower()
        self.scaler     = cfg.get('scaler_type', 'robust')
        self.patience   = int(cfg.get('early_stop_patience_steps', -1))
        self.val_check  = int(cfg.get('val_check_steps', 100))
        self.input_mult = int(cfg.get('input_size_mult', 2))
        self.windows_bs = int(cfg.get('windows_batch_size', 1024))
        self.accelerator = cfg.get('accelerator', None)
        self.progress_bar = bool(cfg.get('progress_bar', True))
        self.root_dir   = cfg.get('default_root_dir', None)
        self.nf         = None
        self._model_name = None
        self._fallback  = None

    # ──────────────────────────────────────────────────────────────────────────
    def _build_model(self):
        """
        Build the best available neural forecasting model.
        Priority: NBEATS-Interpretable → NBEATS-generic → NHITS
        """
        from neuralforecast import NeuralForecast

        trainer_kwargs = {}
        if self.accelerator:
            trainer_kwargs = dict(accelerator=self.accelerator, devices=1)
        if not self.progress_bar:
            trainer_kwargs.update(enable_progress_bar=False, enable_model_summary=False)
        if self.root_dir:
            trainer_kwargs['default_root_dir'] = str(self.root_dir)
        common = dict(
            h                     = self.horizon,
            input_size            = self.horizon * self.input_mult,
            max_steps             = self.max_steps,
            batch_size            = self.batch_size,
            windows_batch_size    = self.windows_bs,
            learning_rate         = self.lr,
            loss                  = _make_loss(self.loss),
            random_seed           = self.config.get('seed', 42),
            scaler_type           = self.scaler,
            start_padding_enabled = True,   # allow series shorter than input_size
            early_stop_patience_steps = self.patience,
            val_check_steps       = self.val_check,
            **trainer_kwargs,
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
        validation (and, with early_stop_patience_steps > 0, early-stopping) set.
        """
        logger.info("Initialising neural forecasting model...")
        self.nf = self._build_model()

        if val_df is not None:
            fit_df   = pd.concat([train_df, val_df]).sort_values(['unique_id', 'ds'])
            val_size = int(val_df['ds'].nunique())
        else:
            fit_df   = train_df
            val_size = 0
        if self.patience > 0 and val_size == 0:
            raise ValueError('early stopping needs a validation window (val_df)')

        # Drop series too short to survive val_size removal (need ≥ val_size+1 rows).
        # New items released in the last few days of the val window can have only
        # 1–2 timestamps; neuralforecast rejects them even with start_padding_enabled.
        # They get a mean-of-history forecast in predict() instead of none at all.
        min_len = val_size + 1
        counts  = fit_df.groupby('unique_id')['ds'].count()
        keep    = counts[counts >= min_len].index
        short   = counts.index.difference(keep)
        future  = pd.date_range(pd.to_datetime(fit_df['ds']).max() + pd.Timedelta(days=1),
                                periods=self.horizon, freq='D')
        self._fallback = fallback_forecasts(fit_df, short, future)
        if len(short) > 0:
            logger.info(f"Dropping {len(short)} series with < {min_len} timestamps "
                        f"(new items with too little history); mean fallback.")
            fit_df = fit_df[fit_df['unique_id'].isin(keep)]

        logger.info(f"Fitting {self._model_name} (loss={self.loss}, scaler={self.scaler}, "
                    f"max_steps={self.max_steps}, patience={self.patience}, val_size={val_size}, "
                    f"series={fit_df['unique_id'].nunique()}, rows={len(fit_df):,})...")
        self.nf.fit(df=fit_df, val_size=val_size)
        mdl = self.nf.models[0]
        tr = getattr(mdl, 'train_trajectories', None) or []
        va = getattr(mdl, 'valid_trajectories', None) or []
        self.trained_steps = int(tr[-1][0]) if tr else None
        self.best_val = min(va, key=lambda t: float(t[1])) if va else None
        logger.info(f"{self._model_name} training complete: {self.trained_steps} steps; "
                    f"val trajectory {[(int(s), round(float(v), 4)) for s, v in va]}")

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
        preds = preds[['unique_id', 'ds', fc_col]].rename(columns={fc_col: 'fc'})
        if self._fallback is not None and len(self._fallback):
            preds = pd.concat([preds, self._fallback], ignore_index=True)

        forecasts = np.clip(preds['fc'].to_numpy(dtype=float), 0.0, None)

        return pd.DataFrame({
            'series_id':      preds['unique_id'],
            'date':           pd.to_datetime(preds['ds']),
            'point_forecast': forecasts,
            'lower':          forecasts,
            'upper':          forecasts,
        })
