"""
LightGBM Global Cross-Learning Model

Implements a single model trained on all series jointly — the dominant M5
baseline approach used by every top-10 Kaggle solution.

Key design decisions (informed by Kaggle top solutions):
  - Tweedie loss (power=1.1): handles zero-inflated / sparse retail demand
  - num_leaves=128, n_estimators=700 w/ early stopping: capacity without overfit
  - feature_fraction=0.6, bagging_fraction=0.8: standard M5 stochastic bagging
  - lambda_l2=0.1: light L2 regularisation
  - Feature importance saved as artifact for transparency

Direct (non-recursive) multi-step forecasting:
  All test rows have lag features that look back >= 28 days (beyond the test
  horizon), so there is no leakage and no need for recursive inference.
"""

import logging
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Prevent OpenMP double-init segfault (macOS + PyTorch in same process)
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import lightgbm as lgb
from .base import BaseModel

logger = logging.getLogger(__name__)

# Columns that must not be used as model features
_EXCLUDE = frozenset({
    'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id',
    'd', 'sales', 'date',
})


class LightGBMGlobalModel(BaseModel):
    def __init__(self, config: dict):
        super().__init__(config)
        user_p = config.get('models', {}).get('lightgbm', {}).get('params', {})

        # Defaults informed by Kaggle M5 top solutions
        self.params = {
            'objective':               'tweedie',
            'tweedie_variance_power':  1.1,
            'metric':                  'rmse',
            'boosting_type':           'gbdt',
            'learning_rate':           0.05,
            'num_leaves':              128,
            'min_data_in_leaf':        20,
            'feature_fraction':        0.6,
            'bagging_fraction':        0.8,
            'bagging_freq':            1,
            'lambda_l2':               0.1,
            'num_threads':             4,
            'verbose':                 -1,
            'seed':                    config.get('seed', 42),
        }
        self.params.update(user_p)

        self.model    = None
        self.features = None
        self._artifact_dir = Path(config.get('data', {}).get('artifacts_dir', 'artifacts'))

    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        Train a single global model on all series.

        train_df must contain all engineered features + 'sales' target column.
        """
        logger.info("Preparing LightGBM dataset...")

        self.features = [c for c in train_df.columns if c not in _EXCLUDE]
        cat_features  = [c for c in ['event_name_1'] if c in self.features]

        logger.info(f"Feature count: {len(self.features)}")
        logger.debug(f"Features: {self.features}")

        train_ds = lgb.Dataset(
            train_df[self.features],
            label            = train_df['sales'],
            categorical_feature = cat_features or 'auto',
            free_raw_data    = False,
        )

        valid_sets = [train_ds]
        callbacks  = [lgb.log_evaluation(period=100)]
        n_rounds   = self.params.pop('n_estimators', 700)

        if val_df is not None and not val_df.empty:
            val_ds = lgb.Dataset(
                val_df[self.features],
                label            = val_df['sales'],
                reference        = train_ds,
                categorical_feature = cat_features or 'auto',
                free_raw_data    = False,
            )
            valid_sets.append(val_ds)
            callbacks.append(lgb.early_stopping(stopping_rounds=50, verbose=True))

        logger.info(f"Training LightGBM (n_rounds={n_rounds})...")
        self.model = lgb.train(
            self.params,
            train_ds,
            num_boost_round = n_rounds,
            valid_sets      = valid_sets,
            callbacks       = callbacks,
        )
        logger.info(f"Best iteration: {self.model.best_iteration}")

        # ── Feature importance ────────────────────────────────────────────────
        self._save_feature_importance()

    # ──────────────────────────────────────────────────────────────────────────
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Generate point forecasts for all rows in test_df."""
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        logger.info("Generating LightGBM predictions...")

        preds = np.clip(self.model.predict(test_df[self.features]), 0.0, None)

        return pd.DataFrame({
            'series_id':      test_df['id'].values,
            'date':           test_df['date'].values,
            'point_forecast': preds,
            'lower':          preds,
            'upper':          preds,
        })

    # ──────────────────────────────────────────────────────────────────────────
    def _save_feature_importance(self):
        try:
            self._artifact_dir.mkdir(parents=True, exist_ok=True)
            imp = pd.DataFrame({
                'feature':   self.model.feature_name(),
                'gain':      self.model.feature_importance(importance_type='gain'),
                'split':     self.model.feature_importance(importance_type='split'),
            }).sort_values('gain', ascending=False)
            path = self._artifact_dir / 'lgbm_feature_importance.csv'
            imp.to_csv(path, index=False)
            logger.info(f"Feature importance saved → {path}")
            logger.info("Top-10 features by gain:\n" + imp.head(10).to_string(index=False))
        except Exception as exc:
            logger.warning(f"Could not save feature importance: {exc}")
