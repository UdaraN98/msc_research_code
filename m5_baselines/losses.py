"""
Loss functions for Mamba SSM training.

All losses operate in *normalized* scale (y = sales / series_max_scale ≥ 0).
"""

import torch
import torch.nn.functional as F


def tweedie_nll(z: torch.Tensor, y: torch.Tensor, p: float = 1.3) -> torch.Tensor:
    """
    Numerically stable Tweedie negative log-likelihood (1 < p < 2).

    Parameters
    ----------
    z : (..., horizon)  raw model output = log(μ_normalized).
    y : (..., horizon)  nonneg normalized sales (y = sales / scale ≥ 0).
    p : Tweedie power in (1, 2).  p→1: Poisson-like; p→2: Gamma-like.

    Tweedie log-likelihood kernel (y-constant terms omitted):
        ℓ(μ, y) = y·μ^(1−p)/(1−p) − μ^(2−p)/(2−p)
    NLL in log-space (μ = exp(z)):
        −ℓ = exp(z·(2−p))/(2−p) − y·exp(z·(1−p))/(1−p)

    Gradient correctness (key test for 1 < p < 2):
        d(−ℓ)/dz = exp(z·(2−p)) − y·exp(z·(1−p))
        When y>0 and z→−∞: exp(z·(1−p)) = exp(z·(neg)) → +∞, so gradient
        is dominated by −y·exp(z·(1−p)) → −∞  (strongly negative).
        This pushes z upward → μ increases → correct for zero-inflated data.

    MPS-safe: all ops are element-wise exp/mul, no float64.
    """
    z = z.clamp(-30.0, 15.0)
    term1 = y * torch.exp(z * (1.0 - p)) / (1.0 - p)
    term2 = torch.exp(z * (2.0 - p)) / (2.0 - p)
    return (term2 - term1).mean()


def tweedie_nll_full(z: torch.Tensor, y: torch.Tensor, p: float = 1.3) -> torch.Tensor:
    """Same as tweedie_nll but returns the per-element loss (unreduced)."""
    z = z.clamp(-30.0, 15.0)
    term1 = y * torch.exp(z * (1.0 - p)) / (1.0 - p)
    term2 = torch.exp(z * (2.0 - p)) / (2.0 - p)
    return term2 - term1
