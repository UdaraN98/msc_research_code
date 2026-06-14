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


# ─────────────────────────────────────────────────────────────────────────────

class SSMGlobalBase(BaseModel):
    """
    Abstract base class for global SSM forecasting models.

    Subclasses implement only `_build_network()`, which returns an
    nn.Module that maps (B, SEQ_LEN, 1) → (B, horizon).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.batch_size = 256
        self.epochs     = 30
        self.lr         = 1e-3
        self.net        = None
        self.scales_    = {}    # {series_id: float}
        self.history_   = None  # combined train+val, for predict()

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

    def _build_train_tensors(
        self, combined: pd.DataFrame
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (X, Y) tensors from a combined train+val DataFrame."""
        all_x, all_y = [], []
        for uid, grp in combined.groupby('id'):
            vals  = grp.sort_values('date')['sales'].values.astype(np.float32)
            scale = self.scales_[uid]
            xs, ys = self._make_sequences(vals / scale, self.horizon)
            all_x.extend(xs)
            all_y.extend(ys)

        if not all_x:
            raise RuntimeError("No training windows — check data columns / split.")

        X = torch.tensor(np.array(all_x, dtype=np.float32)).unsqueeze(-1)  # (N, L, 1)
        Y = torch.tensor(np.array(all_y, dtype=np.float32))                 # (N, horizon)
        logger.info(f"  {len(X):,} windows from {combined['id'].nunique()} series")
        return X, Y

    # ── fit ───────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None, **kwargs):
        """
        Parameters
        ----------
        train_df : DataFrame with columns 'id', 'date', 'sales'
        val_df   : same schema; concatenated with train so predict() covers test period
        **kwargs : ignored here; used by MambaDiffReconModel for S-matrix args
        """
        needed  = ['id', 'date', 'sales']
        dfs     = [train_df[needed]] + ([val_df[needed]] if val_df is not None else [])
        combined = pd.concat(dfs).sort_values(['id', 'date'])
        combined['date'] = pd.to_datetime(combined['date'])

        self.history_ = combined.copy()
        self.scales_  = combined.groupby('id')['sales'].max().clip(lower=1).to_dict()

        X, Y = self._build_train_tensors(combined)
        self._train_loop(X, Y)

    def _train_loop(self, X: torch.Tensor, Y: torch.Tensor,
                    extra_epochs: int = 0, extra_loss_fn=None):
        """
        Core training loop.  Called from fit() and (optionally) a reconciliation
        fine-tuning stage via extra_epochs / extra_loss_fn.
        """
        loader = DataLoader(
            TensorDataset(X, Y), batch_size=self.batch_size,
            shuffle=True, drop_last=False,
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
            hist  = (
                self.history_[self.history_['id'] == uid]
                .sort_values('date')['sales']
                .values.astype(np.float32)
            )
            if len(hist) < SEQ_LEN:
                hist = np.concatenate([np.zeros(SEQ_LEN - len(hist), dtype=np.float32), hist])

            ctx = (hist[-SEQ_LEN:] / scale).reshape(1, SEQ_LEN, 1)
            xt  = torch.tensor(ctx).to(self.device)

            with torch.no_grad():
                pred_scaled = self.net(xt).cpu().numpy().flatten()

            forecast = np.clip(pred_scaled * scale, 0.0, None)
            dates = sorted(test_df[test_df['id'] == uid]['date'].unique())
            for i, d in enumerate(dates[:self.horizon]):
                f = float(forecast[i]) if i < len(forecast) else 0.0
                rows.append({'series_id': uid, 'date': d, 'point_forecast': f,
                             'lower': f, 'upper': f})

        return pd.DataFrame(rows)
