"""
Post-hoc hierarchical reconciliation (Hyndman / Wickramasuriya MinT family).

Distinction from the Stage-2 losses in `reconciliation_losses.py`
-----------------------------------------------------------------
Those train the *bottom-level* network so that `S @ pred_bottom` matches
all-level actuals — hierarchically-informed training, a multi-task objective.
This module is reconciliation in the forecasting-literature sense: take
**independent base forecasts for every node** (which are therefore incoherent
— the children do not sum to their parent) and project them onto the coherent
subspace.

Why that distinction matters here: reconciling `S @ bottom` is a mathematical
no-op.  The MinT projection satisfies `P S = S`, so applying it to an already
coherent vector returns the input unchanged (verified at 1.8e-10 on this
project's S matrix).  Reconciliation only does work when the base forecasts
are genuinely incoherent, which requires forecasting the aggregate nodes
independently rather than deriving them by summation.

Methods
-------
    bu           bottom-up: keep the bottom base forecasts, discard the
                 aggregates (this is what deriving aggregates via S already
                 does, so it is the natural control)
    ols          W = I                       (Hyndman et al. 2011)
    wls_struct   W = diag(S 1)               structural scaling
    wls_var      W = diag(residual variance) per-series variance scaling
    mint_shrink  W = shrunk full covariance  (Wickramasuriya et al. 2019)

All return **bottom-level** forecasts in `bottom_ids` order; the caller
recovers every other level with `S @ bottom`, which is coherent by
construction.
"""

import logging

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)

METHODS = ('bu', 'ols', 'wls_struct', 'wls_var', 'mint_shrink')


def _shrunk_covariance(residuals: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf style shrinkage toward the diagonal.

    residuals : (n_all, n_obs) base-forecast errors.

    With n_obs (a 28-day validation window) far below n_all, the sample
    covariance is massively rank-deficient and not invertible, which is
    exactly the regime MinT-shrink was designed for: shrink toward the
    diagonal target so the result is well conditioned.
    """
    n, T = residuals.shape
    denom = max(T - 1, 1)
    r = residuals - residuals.mean(axis=1, keepdims=True)
    S_samp = (r @ r.T) / denom
    target = np.diag(np.diag(S_samp))

    # Shrinkage intensity, Schäfer & Strimmer (2005) eq. 2 with the diagonal
    # target:  lambda* = sum_{i!=j} Var(r_ij) / sum_{i!=j} r_ij^2
    #
    #   Z        standardised centred residuals, so sum_t Z_it^2 = T-1
    #   r_ij     sample correlation = (Z Z')_ij / (T-1)
    #   Var(r_ij) = T/(T-1)^3 * [ sum_t (Z_it Z_jt)^2 - (T-1)^2/T * r_ij^2 ]
    #
    # The T/(T-1)^3 factor matters: dropping it inflates the numerator by
    # roughly (T-1) and pins lambda at 1.0, which silently discards the entire
    # off-diagonal covariance and reduces MinT-shrink to WLS-var.
    sd = np.sqrt(np.diag(S_samp))
    sd[sd == 0] = 1.0
    Z = r / sd[:, None]
    C = (Z @ Z.T) / denom                       # correlation matrix
    off = ~np.eye(n, dtype=bool)
    sum_w2 = (Z ** 2) @ (Z ** 2).T
    var_r = (T / denom ** 3) * (sum_w2 - (denom ** 2 / T) * C ** 2)
    num = float(np.sum(var_r[off]))
    den = float(np.sum(C[off] ** 2))
    lam = 0.0 if den <= 0 else float(np.clip(num / den, 0.0, 1.0))
    logger.info(f'  MinT-shrink: shrinkage intensity lambda = {lam:.4f}')
    return (1 - lam) * S_samp + lam * target


def build_G(
    S: sparse.csr_matrix,
    method: str = 'ols',
    residuals: np.ndarray | None = None,
    ridge: float = 1e-8,
    bottom_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Reconciliation matrix G, shape (n_bottom, n_all), so bottom = G @ y_hat.

    S           : (n_all, n_bottom) summing matrix.
    residuals   : (n_all, n_obs) base-forecast errors; required for wls_var and
                  mint_shrink, ignored otherwise.
    bottom_rows : (n_bottom,) row indices of the bottom series within S, in
                  bottom_ids order.  REQUIRED for method='bu'.  It cannot be
                  inferred from S: in a single-store subset levels 10/11/12 are
                  identical, so 3 x n_bottom rows have a row-sum of 1 and leaf
                  detection over-counts every leaf threefold.
    """
    if method not in METHODS:
        raise ValueError(f'unknown method {method!r}; expected one of {METHODS}')

    n_all, n_bottom = S.shape
    Sd = S.toarray() if sparse.issparse(S) else np.asarray(S)

    if method == 'bu':
        # Keep the bottom rows of y_hat, discard every aggregate.  The caller
        # must say which rows those are: the bottom block is a permutation of
        # the identity (not the identity), so positional slicing mis-orders
        # series, and row-sum-based leaf detection over-counts wherever the
        # hierarchy has degenerate duplicate levels.
        if bottom_rows is None:
            raise ValueError(
                "method='bu' requires bottom_rows (indices of the bottom series "
                "in S-row order); it cannot be inferred from S when the "
                "hierarchy contains duplicate levels."
            )
        bottom_rows = np.asarray(bottom_rows)
        if bottom_rows.shape != (n_bottom,):
            raise ValueError(
                f'bottom_rows must have shape ({n_bottom},), got {bottom_rows.shape}'
            )
        G = np.zeros((n_bottom, n_all), dtype=np.float64)
        G[np.arange(n_bottom), bottom_rows] = 1.0
        return G

    if method == 'ols':
        Winv = np.ones(n_all)
    elif method == 'wls_struct':
        Winv = 1.0 / np.maximum(Sd.sum(axis=1), 1.0)
    elif method == 'wls_var':
        if residuals is None:
            raise ValueError("method='wls_var' requires residuals")
        v = residuals.var(axis=1)
        Winv = 1.0 / np.maximum(v, 1e-8)
    else:  # mint_shrink
        if residuals is None:
            raise ValueError("method='mint_shrink' requires residuals")
        W = _shrunk_covariance(residuals)
        W.flat[:: n_all + 1] += ridge
        # G = (S' W^-1 S)^-1 S' W^-1, computed via solves rather than an
        # explicit inverse of the (n_all x n_all) covariance.
        WiS = np.linalg.solve(W, Sd)              # (n_all, n_bottom)
        A = Sd.T @ WiS                            # (n_bottom, n_bottom)
        A.flat[:: n_bottom + 1] += ridge
        return np.linalg.solve(A, WiS.T)          # (n_bottom, n_all)

    # Diagonal-W closed form
    WiS = Sd * Winv[:, None]                      # W^-1 S
    A = Sd.T @ WiS                                # S' W^-1 S
    A.flat[:: n_bottom + 1] += ridge
    return np.linalg.solve(A, WiS.T)              # (n_bottom, n_all)


def reconcile(
    y_hat_all: np.ndarray,
    S: sparse.csr_matrix,
    method: str = 'ols',
    residuals: np.ndarray | None = None,
    non_negative: bool = True,
    bottom_rows: np.ndarray | None = None,
    backend: str = 'numpy',
    device: str = 'cpu',
) -> np.ndarray:
    """Reconcile independent base forecasts.

    y_hat_all : (n_all, H) base forecasts in S-row order.
    backend   : 'numpy' — dense float64, the numerical reference.
                'torch' — matrix-free CG on `device` ('mps'/'cuda'/'cpu'),
                          float32.  Agrees with the reference to ~1e-3
                          relative and is what scales past one store: it never
                          materialises S or the MinT covariance.
    Returns   : (n_bottom, H) reconciled bottom forecasts in S-column order.
    """
    if backend == 'torch':
        from .reconcile_torch import reconcile_torch
        return reconcile_torch(
            y_hat_all, S, method=method, residuals=residuals,
            bottom_rows=bottom_rows, device=device,
            non_negative=non_negative,
        )
    if backend != 'numpy':
        raise ValueError(f"backend must be 'numpy' or 'torch', got {backend!r}")

    G = build_G(S, method=method, residuals=residuals, bottom_rows=bottom_rows)
    bottom = G @ y_hat_all
    if non_negative:
        bottom = np.clip(bottom, 0.0, None)
    return bottom


def coherence_error(y_all: np.ndarray, S: sparse.csr_matrix, bottom: np.ndarray) -> float:
    """Max absolute violation of the summing constraints (0 == coherent)."""
    Sd = S.toarray() if sparse.issparse(S) else np.asarray(S)
    return float(np.abs(y_all - Sd @ bottom).max())
