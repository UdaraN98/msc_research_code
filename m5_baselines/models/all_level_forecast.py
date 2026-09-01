"""
Independent base forecasts for every hierarchy node.

Post-hoc reconciliation needs base forecasts that are *incoherent* — each node
forecast on its own, so children do not sum to their parent.  The SSM is a
global, per-series scale-normalised model, so it can forecast an aggregate node
directly once given that node's own history (obtained by applying the summing
matrix to the bottom-level history).

`SSMGlobalBase.predict` filters `self.history_` per series, which is O(n_series
x n_rows) and far too slow at n_all ~ 9k.  This module builds the context
matrix once and runs the network in batches instead.
"""

import logging

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .ssm_base import SEQ_LEN

logger = logging.getLogger(__name__)


def build_all_level_history(
    bottom_hist: pd.DataFrame,
    S: sparse.csr_matrix,
    series_order: dict,
) -> tuple[np.ndarray, list, np.ndarray]:
    """Aggregate bottom-level history to every node.

    bottom_hist : long frame with [id, date, sales].
    Returns (H_all, all_ids, dates) where H_all is (n_all, T) in S-row order.
    """
    bottom_ids, all_ids = series_order['bottom'], series_order['all']
    piv = (bottom_hist.pivot_table(index='id', columns='date',
                                   values='sales', aggfunc='sum')
           .reindex(index=bottom_ids)
           .sort_index(axis=1))
    dates = piv.columns.to_numpy()
    B = np.nan_to_num(piv.to_numpy(dtype=np.float32), nan=0.0)   # (n_bottom, T)
    H_all = (S @ B).astype(np.float32)                            # (n_all, T)
    logger.info(f'All-level history: {H_all.shape[0]:,} nodes x {H_all.shape[1]:,} days')
    return H_all, all_ids, dates


def batch_forecast(
    model,
    ctx: np.ndarray,
    scales: np.ndarray,
    future_cov: np.ndarray | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Run the trained network over many series at once.

    ctx        : (n, SEQ_LEN) raw (unnormalised) context values.
    scales     : (n,) per-series scale, matching training normalisation.
    future_cov : (horizon, cov_dim) calendar block, shared by all series
                 (calendar is identical across series for a given date).
    Returns    : (n, horizon) forecasts on the original scale.
    """
    net = model.net
    net.eval()
    dev = model.device
    n = ctx.shape[0]
    out = np.zeros((n, model.horizon), dtype=np.float32)

    fc_t = None
    if future_cov is not None:
        fc_t = torch.tensor(future_cov, dtype=torch.float32, device=dev).unsqueeze(0)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            sl = slice(i, min(i + batch_size, n))
            sc = np.maximum(scales[sl], 1e-8)[:, None]
            x = (ctx[sl] / sc).astype(np.float32)
            xt = torch.tensor(x, device=dev).unsqueeze(-1)        # (b, L, 1)
            kw = {}
            if fc_t is not None:
                kw['future_cov'] = fc_t.expand(xt.shape[0], -1, -1)
            z = net(xt, **kw).cpu().numpy()
            if model.loss_type == 'tweedie':
                z = np.exp(np.clip(z, -30.0, 15.0))
            out[sl] = z * sc
    return np.clip(out, 0.0, None)


def all_level_base_forecasts(
    model,
    bottom_hist: pd.DataFrame,
    S: sparse.csr_matrix,
    series_order: dict,
    forecast_dates,
    future_cov_source: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list]:
    """Independent (incoherent) base forecasts for all n_all nodes.

    Returns (Y_hat, all_ids) with Y_hat of shape (n_all, horizon), S-row order.
    """
    H_all, all_ids, _ = build_all_level_history(bottom_hist, S, series_order)

    ctx = H_all[:, -SEQ_LEN:]
    if ctx.shape[1] < SEQ_LEN:
        pad = np.zeros((ctx.shape[0], SEQ_LEN - ctx.shape[1]), dtype=np.float32)
        ctx = np.concatenate([pad, ctx], axis=1)

    # Same per-series scaling rule the model trained under: max over history,
    # floored at 1.  Aggregates are orders of magnitude larger than leaves, so
    # this is what keeps them in the network's trained input range.
    scales = np.maximum(H_all.max(axis=1), 1.0).astype(np.float32)

    fcov = None
    if getattr(model, 'future_cov_enabled', False) and model.future_cov_ is not None:
        fcov = model.future_cov_.rows_for(np.asarray(forecast_dates))
        if len(fcov) != model.horizon:
            raise ValueError(
                f'expected {model.horizon} forecast dates, got {len(fcov)}'
            )

    Y = batch_forecast(model, ctx, scales, future_cov=fcov)
    logger.info(f'Base forecasts: {Y.shape[0]:,} nodes x {Y.shape[1]} steps')
    return Y, all_ids


def incoherence(Y_hat: np.ndarray, S: sparse.csr_matrix, series_order: dict) -> float:
    """How far the base forecasts are from satisfying the summing constraints.

    Zero would mean they were derived by aggregation (and reconciliation would
    be a no-op); a positive value is what makes reconciliation meaningful.
    """
    bottom_ids, all_ids = series_order['bottom'], series_order['all']
    pos = {sid: i for i, sid in enumerate(all_ids)}
    rows = np.array([pos[b] for b in bottom_ids])
    return float(np.abs(Y_hat - S @ Y_hat[rows]).max())
