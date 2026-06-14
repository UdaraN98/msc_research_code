"""
Shared training infrastructure for S4 and Mamba global models.

One neural network is trained across all 3,049 bottom-level series
using sliding windows of length SEQ_LEN (56 = 2 × horizon).  Series are
scaled per-series by their maximum training sales value.  Windows whose
entire forecast horizon is zero are discarded to avoid training on silent
periods for inactive items.
"""

import logging
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from abc import abstractmethod
from .base import BaseModel

logger = logging.getLogger(__name__)

SEQ_LEN = 56   # lookback = 2 × horizon, matches N-BEATS input_size
STRIDE  = 7    # sample one window per week to bound dataset size

# Full engineered-feature set (sales + 36 features = input_dim 37).
DEFAULT_FEATURE_COLS = (
    # calendar
    'wday', 'month', 'is_weekend', 'has_event', 'is_sporting', 'is_cultural',
    'is_national', 'is_religious', 'year', 'week_of_year', 'day_of_month', 'quarter',
    # SNAP
    'snap', 'snap_foods',
    # price
    'sell_price', 'price_max', 'price_min', 'price_norm', 'price_momentum',
    'price_changed', 'release',
    # lags
    'lag_28', 'lag_35', 'lag_42', 'lag_56', 'lag_91', 'lag_182',
    # rolling stats
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28', 'rolling_mean_56',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_28', 'rolling_std_56',
    'rolling_trend',
)

# Lag / rolling-mean / rolling-std columns: normalised by series `scale`
# rather than z-scored, since they live on the same scale as `sales`.
SALES_SCALE_COLS = frozenset({
    'lag_28', 'lag_35', 'lag_42', 'lag_56', 'lag_91', 'lag_182',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28', 'rolling_mean_56',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_28', 'rolling_std_56',
})

# Feature subset for direct-multistep SSMs: excludes calendar/SNAP columns,
# which would otherwise leak the forecast date into the input window.
SSM_SAFE_FEATURE_COLS = (
    'lag_28', 'lag_35', 'lag_42', 'lag_56', 'lag_91', 'lag_182',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28', 'rolling_mean_56',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_28', 'rolling_std_56', 'rolling_trend',
    'sell_price', 'price_max', 'price_min', 'price_norm', 'price_momentum',
    'price_changed', 'release',
)


def set_seed(seed: int):
    """Seed Python, NumPy, and PyTorch (CPU + MPS/CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────

class SSMGlobalBase(BaseModel):
    """
    Abstract base class for global SSM forecasting models.

    Subclasses implement only `_build_network()`, which returns an
    nn.Module that maps (B, SEQ_LEN, input_dim) → (B, horizon).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.batch_size = 256
        self.epochs     = 30
        self.lr         = 1e-3
        self.net        = None
        self.scales_    = {}    # {series_id: float}
        self.history_   = None  # combined train+val, for predict()

        # Feature-augmented input mode ('raw' | 'features').
        self.input_mode    = 'raw'
        self.feature_cols  = []
        self.feat_mean_    = {}  # {col: float} global z-score stats
        self.feat_std_     = {}  # {col: float} global z-score stats
        self.feat_history_ = None  # combined train+val incl. feature cols

        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        logger.info(f"{self.__class__.__name__} using device: {self.device}")

    # ── abstract ──────────────────────────────────────────────────────────────
    @abstractmethod
    def _build_network(self) -> nn.Module:
        ...

    @property
    def input_dim(self) -> int:
        """Number of features per timestep: 1 (sales) + n extra features."""
        if self.input_mode == 'features':
            return 1 + len(self.feature_cols)
        return 1

    # ── data helpers ──────────────────────────────────────────────────────────
    @staticmethod
    def _make_sequences(values: np.ndarray, horizon: int,
                        stride: int = STRIDE) -> tuple:
        """
        Slide a window of SEQ_LEN over *values* and collect (x, y) pairs.
        Windows whose y is entirely zero are skipped (inactive items).
        """
        xs, ys = [], []
        for i in range(0, len(values) - SEQ_LEN - horizon + 1, stride):
            y = values[i + SEQ_LEN: i + SEQ_LEN + horizon]
            if y.sum() > 0:
                xs.append(values[i: i + SEQ_LEN])
                ys.append(y)
        return xs, ys

    def _build_feat_matrix(self, grp_sorted: pd.DataFrame, scale: float) -> np.ndarray:
        """
        Build a (n_days, input_dim) feature matrix for one series.

        Column 0      : sales / scale
        Columns 1..k  : lag/rolling columns / scale
        Columns k..n  : all other feature columns z-scored by global stats
        """
        n_days = len(grp_sorted)
        mat = np.zeros((n_days, 1 + len(self.feature_cols)), dtype=np.float32)
        mat[:, 0] = grp_sorted['sales'].values.astype(np.float32) / scale

        for j, col in enumerate(self.feature_cols, start=1):
            if col not in grp_sorted.columns:
                continue
            vals = grp_sorted[col].values.astype(np.float32)
            if col in SALES_SCALE_COLS:
                vals = vals / max(scale, 1e-8)
            else:
                mean = self.feat_mean_.get(col, 0.0)
                std = self.feat_std_.get(col, 1.0)
                vals = (vals - mean) / max(abs(std), 1e-8)
            mat[:, j] = np.nan_to_num(vals, nan=0.0)

        return mat

    def _build_train_tensors(
        self, combined: pd.DataFrame
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (X, Y) tensors from a combined train+val DataFrame."""
        all_x, all_y = [], []
        for uid, grp in combined.groupby('id'):
            grp_s = grp.sort_values('date')
            vals  = grp_s['sales'].values.astype(np.float32)
            scale = self.scales_[uid]

            if self.input_mode == 'raw':
                xs, ys = self._make_sequences(vals / scale, self.horizon)
                all_x.extend(xs)
                all_y.extend(ys)
                continue

            feat_mat = self._build_feat_matrix(grp_s, scale)
            for i in range(0, len(vals) - SEQ_LEN - self.horizon + 1, STRIDE):
                y_raw = vals[i + SEQ_LEN: i + SEQ_LEN + self.horizon]
                if y_raw.sum() > 0:
                    all_x.append(feat_mat[i: i + SEQ_LEN])
                    all_y.append(y_raw / scale)

        if not all_x:
            raise RuntimeError("No training windows — check data columns / split.")

        X_arr = np.array(all_x, dtype=np.float32)
        if self.input_mode == 'raw':
            X = torch.tensor(X_arr).unsqueeze(-1)  # (N, L, 1)
        else:
            X = torch.tensor(X_arr)                # (N, L, input_dim)
        Y = torch.tensor(np.array(all_y, dtype=np.float32))  # (N, horizon)
        logger.info(
            f"  {len(X):,} windows from {combined['id'].nunique()} series "
            f"[input_dim={self.input_dim}, mode={self.input_mode}]"
        )
        return X, Y

    # ── fit ───────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None, **kwargs):
        """
        Parameters
        ----------
        train_df : DataFrame with at least 'id', 'date', 'sales'.
                   If input_mode='features', must also have feature columns.
        val_df   : same schema; concatenated with train so predict() covers the
                   test period.
        **kwargs : forwarded to subclasses (e.g. S_matrix for reconciliation).
        """
        needed = ['id', 'date', 'sales']
        if self.input_mode == 'features':
            present = [c for c in self.feature_cols if c in train_df.columns]
            if not present:
                logger.warning(
                    "input_mode='features' but no feature columns found in "
                    "train_df — falling back to raw mode."
                )
                self.input_mode = 'raw'
            else:
                if len(present) < len(self.feature_cols):
                    missing = set(self.feature_cols) - set(present)
                    logger.warning(f"Feature columns missing from train_df: {missing}")
                self.feature_cols = present
                needed = needed + present

        dfs = [train_df[needed]]
        if val_df is not None:
            dfs.append(val_df[needed])
        combined = pd.concat(dfs).sort_values(['id', 'date'])
        combined['date'] = pd.to_datetime(combined['date'])

        self.history_ = combined[['id', 'date', 'sales']].copy()
        self.scales_  = combined.groupby('id')['sales'].max().clip(lower=1).to_dict()

        if self.input_mode == 'features':
            self.feat_history_ = combined.copy()
            train_only  = train_df[needed]
            global_cols = [c for c in self.feature_cols if c not in SALES_SCALE_COLS]
            self.feat_mean_ = train_only[global_cols].mean().to_dict()
            self.feat_std_  = train_only[global_cols].std().fillna(1.0).replace(0.0, 1.0).to_dict()
            logger.info(
                f"Feature mode: {len(self.feature_cols)} feature cols, "
                f"input_dim={self.input_dim}"
            )

        X, Y = self._build_train_tensors(combined)
        self._train_loop(X, Y)

    def _train_loop(self, X: torch.Tensor, Y: torch.Tensor,
                    extra_epochs: int = 0, extra_loss_fn=None):
        """
        Core training loop.  Called from fit() and (optionally) a reconciliation
        fine-tuning stage via extra_epochs / extra_loss_fn.
        """
        generator = torch.Generator()
        generator.manual_seed(torch.initial_seed() % 2**32)
        loader = DataLoader(
            TensorDataset(X, Y), batch_size=self.batch_size,
            shuffle=True, drop_last=False, generator=generator,
        )

        if self.net is None:
            self.net = self._build_network().to(self.device)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        total_epochs = self.epochs + extra_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

        self.net.train()
        for epoch in range(total_epochs):
            epoch_loss = 0.0
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                pred = self.net(bx)
                loss = F.mse_loss(pred, by)
                if extra_loss_fn is not None and epoch >= self.epochs:
                    loss = loss + extra_loss_fn()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                opt.step()
                epoch_loss += loss.item()
            scheduler.step()
            logger.info(
                f"  Epoch {epoch+1}/{total_epochs} | loss={epoch_loss/len(loader):.5f}"
            )

        logger.info(f"{self.__class__.__name__} training complete.")

    # ── predict ───────────────────────────────────────────────────────────────
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("Call fit() before predict().")

        test_df = test_df.copy()
        test_df['date'] = pd.to_datetime(test_df['date'])
        series_ids = test_df['id'].unique()

        self.net.eval()
        rows = []
        for uid in series_ids:
            scale = self.scales_.get(uid, 1.0)

            if self.input_mode == 'raw':
                hist = (
                    self.history_[self.history_['id'] == uid]
                    .sort_values('date')['sales']
                    .values.astype(np.float32)
                )
                if len(hist) < SEQ_LEN:
                    hist = np.concatenate([np.zeros(SEQ_LEN - len(hist), dtype=np.float32), hist])
                ctx = (hist[-SEQ_LEN:] / scale).reshape(1, SEQ_LEN, 1)
            else:
                grp_hist = (
                    self.feat_history_[self.feat_history_['id'] == uid]
                    .sort_values('date')
                )
                grp_test = test_df[test_df['id'] == uid].sort_values('date').copy()
                feat_cols_in_test = [c for c in self.feature_cols if c in grp_test.columns]

                if (
                    not grp_test.empty
                    and 'lag_28' in grp_test.columns
                    and len(feat_cols_in_test) == len(self.feature_cols)
                ):
                    # Test rows carry no 'sales' (the target); use lag_28 — the
                    # actual sales value 28 days prior — as a known proxy so
                    # _build_feat_matrix has a sensible column-0 input.
                    grp_test['sales'] = grp_test['lag_28'].fillna(0.0)
                    n_hist_needed = SEQ_LEN - len(grp_test)
                    grp_ctx = pd.concat(
                        [grp_hist.tail(max(n_hist_needed, 0)), grp_test],
                        ignore_index=True,
                    )
                else:
                    grp_ctx = grp_hist

                feat_mat = self._build_feat_matrix(grp_ctx, scale)
                if len(feat_mat) < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - len(feat_mat), feat_mat.shape[1]), dtype=np.float32)
                    feat_mat = np.concatenate([pad, feat_mat], axis=0)
                ctx = feat_mat[-SEQ_LEN:].reshape(1, SEQ_LEN, -1)

            xt = torch.tensor(ctx).to(self.device)

            with torch.no_grad():
                pred_scaled = self.net(xt).cpu().numpy().flatten()

            forecast = np.clip(pred_scaled * scale, 0.0, None)
            dates = sorted(test_df[test_df['id'] == uid]['date'].unique())
            for i, d in enumerate(dates[:self.horizon]):
                f = float(forecast[i]) if i < len(forecast) else 0.0
                rows.append({'series_id': uid, 'date': d, 'point_forecast': f,
                             'lower': f, 'upper': f})

        return pd.DataFrame(rows)
