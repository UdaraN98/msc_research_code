"""
Post-hoc hierarchical reconciliation on torch (MPS / CUDA / CPU).

Why a separate backend
----------------------
`posthoc_reconciliation.py` is dense float64 NumPy.  That is the numerical
reference, but it does not scale: at 10 stores the summing matrix alone is
11.2 GB dense and MinT-shrink's covariance is 14.7 GB.  It also cannot use
Apple Silicon — MPS has no float64, and sparse CSR tensors raise on MPS
(pinned by tests/test_composite_loss.py::test_sparse_csr_fails_on_mps).

This backend avoids both problems:

* **S is never materialised.**  It is all-ones and 0.13% dense, so it is held
  as COO indices and applied with `index_add_` — the same MPS-safe primitive
  TreeScan uses.  At 10 stores that is 0.01 GB instead of 11.2 GB.
* **The normal equations are solved iteratively.**  Conjugate gradients with a
  Jacobi preconditioner needs only matvecs, so `SᵀW⁻¹S` (n_bottom x n_bottom)
  is never formed either.
* **MinT-shrink uses Woodbury.**  The shrunk covariance is diagonal-plus-
  low-rank, `W = D̃ + UUᵀ` with U of width T (the residual window, 28 here),
  so `W⁻¹` is applied through a T x T solve rather than an n_all x n_all one.
  This is what takes MinT-shrink from 14.7 GB to negligible.

Everything runs in float32, so results are validated against the float64 NumPy
reference in tests/test_reconcile_torch.py rather than assumed equivalent.
"""

import logging

import numpy as np
import torch
from scipy import sparse

logger = logging.getLogger(__name__)


class SummingOperator:
    """Applies S and Sᵀ without materialising S.

    S is (n_all, n_bottom), all entries 1.0, so only the COO coordinates are
    needed.  Both directions are `index_add_`, which is supported on MPS.
    """

    def __init__(self, S: sparse.spmatrix, device: torch.device | str = 'cpu'):
        coo = S.tocoo()
        if not np.allclose(coo.data, 1.0):
            raise ValueError('SummingOperator assumes all-ones S entries')
        self.n_all, self.n_bottom = coo.shape
        self.device = torch.device(device)
        self.rows = torch.as_tensor(coo.row.astype(np.int64), device=self.device)
        self.cols = torch.as_tensor(coo.col.astype(np.int64), device=self.device)

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        """(n_bottom, H) -> (n_all, H)."""
        out = torch.zeros(self.n_all, x.shape[1], dtype=x.dtype, device=x.device)
        return out.index_add_(0, self.rows, x[self.cols])

    def rmatvec(self, y: torch.Tensor) -> torch.Tensor:
        """(n_all, H) -> (n_bottom, H)."""
        out = torch.zeros(self.n_bottom, y.shape[1], dtype=y.dtype, device=y.device)
        return out.index_add_(0, self.cols, y[self.rows])

    def col_weight_sums(self, w: torch.Tensor) -> torch.Tensor:
        """diag(Sᵀ diag(w) S) — used as the Jacobi preconditioner.

        S entries are 0/1 so S[r,j]^2 == S[r,j], making the diagonal just the
        weighted count of rows covering each bottom series.
        """
        out = torch.zeros(self.n_bottom, dtype=w.dtype, device=w.device)
        return out.index_add_(0, self.cols, w[self.rows])


def _cg(A, b: torch.Tensor, M_inv: torch.Tensor, tol: float = 1e-8,
        max_iter: int = 500) -> tuple[torch.Tensor, int, float]:
    """Preconditioned CG solving A x = b for every column of b at once.

    Columns are independent systems sharing one operator, so the scalars
    (alpha, beta, residual norms) are per-column row vectors rather than
    scalars — that is the only difference from textbook CG.
    """
    x = torch.zeros_like(b)
    r = b - A(x)
    z = M_inv.unsqueeze(1) * r
    p = z.clone()
    rz = (r * z).sum(0, keepdim=True)
    b_norm = b.norm(dim=0, keepdim=True).clamp_min(1e-30)

    it, rel = 0, float('inf')
    for it in range(1, max_iter + 1):
        Ap = A(p)
        pAp = (p * Ap).sum(0, keepdim=True)
        alpha = rz / pAp.clamp_min(1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rel = float((r.norm(dim=0, keepdim=True) / b_norm).max())
        if rel < tol:
            break
        z = M_inv.unsqueeze(1) * r
        rz_new = (r * z).sum(0, keepdim=True)
        p = z + (rz_new / rz.clamp_min(1e-30)) * p
        rz = rz_new
    return x, it, rel


def _shrinkage_lambda(R: torch.Tensor) -> float:
    """Schäfer-Strimmer shrinkage intensity toward the diagonal target."""
    n, T = R.shape
    r = R - R.mean(dim=1, keepdim=True)
    denom = max(T - 1, 1)
    var = (r ** 2).sum(1) / denom
    d = var.sqrt().clamp_min(1e-12)
    Z = r / d.unsqueeze(1)                        # standardised residuals
    # Schäfer & Strimmer (2005) with a diagonal target:
    #   lambda* = sum_{i!=j} Var(r_ij) / sum_{i!=j} r_ij^2
    #   Var(r_ij) = T/(T-1)^3 * [ sum_t (Z_it Z_jt)^2 - (T-1)^2/T * r_ij^2 ]
    # The T/(T-1)^3 factor is essential — without it lambda pins at 1.0 and
    # MinT-shrink silently degenerates into WLS-var.
    C = (Z @ Z.T) / denom
    off = ~torch.eye(n, dtype=torch.bool, device=R.device)
    sum_w2 = (Z ** 2) @ (Z ** 2).T
    var_r = (T / denom ** 3) * (sum_w2 - (denom ** 2 / T) * C ** 2)
    num = float(var_r[off].sum())
    den = float((C[off] ** 2).sum())
    return 0.0 if den <= 0 else float(np.clip(num / den, 0.0, 1.0))


class _WoodburyInverse:
    """Applies W⁻¹ for W = D̃ + U Uᵀ (diagonal plus low rank).

    The shrunk MinT covariance is exactly this shape:
        W = (1-λ)/(T-1) · R Rᵀ  +  λ · diag(diag(Ŝ))
    so W⁻¹ costs a T x T solve (T = residual window) instead of n_all x n_all.
    """

    def __init__(self, R: torch.Tensor, lam: float, eps: float = 1e-8):
        n, T = R.shape
        r = R - R.mean(dim=1, keepdim=True)
        denom = max(T - 1, 1)
        diag_S = (r ** 2).sum(1) / denom
        lam = float(np.clip(lam, 1e-6, 1.0))      # λ=0 would make D̃ singular
        self.d = (lam * diag_S).clamp_min(eps)    # D̃ diagonal
        self.U = r * np.sqrt((1.0 - lam) / denom)  # (n, T)
        dinvU = self.U / self.d.unsqueeze(1)
        M = torch.eye(T, dtype=R.dtype, device=R.device) + self.U.T @ dinvU
        self.M = M
        self.dinvU = dinvU

    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        dinv_v = v / self.d.unsqueeze(1)
        inner = torch.linalg.solve(self.M, self.U.T @ dinv_v)
        return dinv_v - self.dinvU @ inner


def reconcile_torch(
    y_hat_all: np.ndarray | torch.Tensor,
    S: sparse.spmatrix,
    method: str = 'ols',
    residuals: np.ndarray | torch.Tensor | None = None,
    bottom_rows: np.ndarray | None = None,
    device: torch.device | str = 'cpu',
    dtype: torch.dtype = torch.float32,
    non_negative: bool = True,
    tol: float = 1e-8,
    max_iter: int = 500,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Reconcile independent base forecasts; returns (n_bottom, H) numpy.

    Mirrors posthoc_reconciliation.reconcile but runs on `device`.
    """
    dev = torch.device(device)
    op = SummingOperator(S, device=dev)
    y = torch.as_tensor(np.asarray(y_hat_all), dtype=dtype, device=dev)

    if method == 'bu':
        if bottom_rows is None:
            raise ValueError("method='bu' requires bottom_rows")
        br = torch.as_tensor(np.asarray(bottom_rows), dtype=torch.long, device=dev)
        out = y[br]
        return (out.clamp_min(0) if non_negative else out).cpu().numpy()

    Sd_rowsum = op.matvec(torch.ones(op.n_bottom, 1, dtype=dtype, device=dev)).squeeze(1)

    Winv_fn = None
    if method == 'ols':
        w = torch.ones(op.n_all, dtype=dtype, device=dev)
    elif method == 'wls_struct':
        w = 1.0 / Sd_rowsum.clamp_min(1.0)
    elif method == 'wls_var':
        if residuals is None:
            raise ValueError("method='wls_var' requires residuals")
        R = torch.as_tensor(np.asarray(residuals), dtype=dtype, device=dev)
        w = 1.0 / R.var(dim=1, unbiased=True).clamp_min(1e-8)
    elif method == 'mint_shrink':
        if residuals is None:
            raise ValueError("method='mint_shrink' requires residuals")
        R = torch.as_tensor(np.asarray(residuals), dtype=dtype, device=dev)
        lam = _shrinkage_lambda(R)
        logger.info(f'  MinT-shrink (torch): shrinkage lambda = {lam:.4f}')
        Winv_fn = _WoodburyInverse(R, lam)
        # Jacobi preconditioner uses the diagonal of W⁻¹ as a stand-in for the
        # full operator; exact preconditioning is not required for correctness.
        w = 1.0 / Winv_fn.d
    else:
        raise ValueError(f'unknown method {method!r}')

    apply_Winv = Winv_fn if Winv_fn is not None else (lambda v: w.unsqueeze(1) * v)

    def A(x: torch.Tensor) -> torch.Tensor:
        # The same Tikhonov ridge the dense reference adds to S'W^-1 S, so both
        # backends solve an identical system and can be compared directly.
        return op.rmatvec(apply_Winv(op.matvec(x))) + ridge * x

    b = op.rmatvec(apply_Winv(y))
    M_inv = 1.0 / (op.col_weight_sums(w) + ridge).clamp_min(1e-12)
    x, iters, rel = _cg(A, b, M_inv, tol=tol, max_iter=max_iter)
    logger.info(f'  CG ({method}, {dev.type}): {iters} iters, rel residual {rel:.2e}')
    if rel > max(tol * 100, 1e-4):
        logger.warning(f'  CG did not converge tightly (rel={rel:.2e}); '
                       'results may be inaccurate')
    if non_negative:
        x = x.clamp_min(0)
    return x.cpu().numpy()
