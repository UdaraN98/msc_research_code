import numpy as np
from scipy.stats import norm
import logging

logger = logging.getLogger(__name__)

def diebold_mariano_test(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray, h: int = 1, loss: str = 'mse') -> tuple:
    """
    Perform the Diebold-Mariano test for predictive accuracy.
    
    Args:
        y_true: Ground truth values.
        y_pred1: Predictions from model 1.
        y_pred2: Predictions from model 2.
        h: Forecast horizon (used for autocorrelation adjustment).
        loss: 'mse' or 'mae'.
        
    Returns:
        tuple: (DM_statistic, p_value)
    """
    logger.info("Computing Diebold-Mariano test...")
    
    e1 = y_true - y_pred1
    e2 = y_true - y_pred2
    
    if loss == 'mse':
        d = e1**2 - e2**2
    elif loss == 'mae':
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("Loss must be 'mse' or 'mae'")
        
    mean_d = np.mean(d)
    
    def autocovariance(d, lag):
        n = len(d)
        mean_d = np.mean(d)
        return np.sum((d[lag:] - mean_d) * (d[:n-lag] - mean_d)) / n
        
    # Calculate variance with autocorrelation adjustment for multi-step forecasts
    gamma_0 = autocovariance(d, 0)
    var_d = gamma_0
    
    for lag in range(1, h):
        var_d += 2 * autocovariance(d, lag)
        
    if var_d <= 0:
        return 0.0, 1.0
        
    n = len(d)
    dm_stat = mean_d / np.sqrt(var_d / n)
    
    # p-value for two-tailed test
    p_value = 2 * (1 - norm.cdf(abs(dm_stat)))
    
    return dm_stat, p_value


# ──────────────────────────────────────────────────────────────────────────────
#  Exact-metric significance for WRMSSE differences
# ──────────────────────────────────────────────────────────────────────────────
#
# Why not diebold_mariano_test above: as used in this project it ran on
# bottom-level squared errors only, flattened across series with h-1 = 27
# Newey-West lags spanning series boundaries.  That ignores 11 of 12 WRMSSE
# levels (where nearly all the between-method spread is) and so could call a
# method "significantly better" while it was far worse on the reported metric.
#
# wrmsse_delta_test recomputes the *exact* WRMSSE under a circular moving-block
# bootstrap over test days (blocks of 7 keep the weekly dependence).  Its point
# estimate is always the reported metric difference.

def wrmsse_delta_test(parts: dict, Q1: np.ndarray, Q2: np.ndarray,
                      block: int = 7, n_boot: int = 2000, seed: int = 0,
                      alpha: float = 0.05) -> dict:
    """Compare two forecasts on WRMSSE.  delta = WRMSSE(1) - WRMSSE(2).

    parts, Q1, Q2 come from metrics.wrmsse_parts / metrics.scaled_sq_errors.
    Returns delta, a percentile CI, and a two-sided bootstrap p-value
    (negative delta = model 1 better).
    """
    from .metrics import wrmsse_from_parts
    n_days = Q1.shape[1]
    if Q2.shape != Q1.shape:
        raise ValueError(f'shape mismatch {Q1.shape} vs {Q2.shape}')
    delta = wrmsse_from_parts(parts, Q1) - wrmsse_from_parts(parts, Q2)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    W = parts['W']
    boots = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n_days, n_blocks)
        idx = ((starts[:, None] + np.arange(block)) % n_days).ravel()[:n_days]
        boots[b] = (W @ np.sqrt(Q1[:, idx].mean(axis=1))
                    - W @ np.sqrt(Q2[:, idx].mean(axis=1)))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    # two-sided p: how often the resampled delta falls on the other side of 0.
    # The +1 keeps it a valid p-value (never exactly 0 from finite resamples).
    p = 2 * min((boots <= 0).sum() + 1, (boots >= 0).sum() + 1) / (n_boot + 1)
    return {'delta': float(delta), 'ci_low': float(lo), 'ci_high': float(hi),
            'p_value': float(min(p, 1.0)), 'n_boot': n_boot, 'block': block}


def paired_delta_summary(deltas) -> dict:
    """Summarise WRMSSE deltas paired over (origin, seed) cells.

    Reports the mean, how many cells favour model 1, an exact two-sided sign
    test and (n >= 6) a Wilcoxon signed-rank p-value.
    """
    from scipy.stats import binomtest, wilcoxon
    d = np.asarray([x for x in deltas if x != 0], dtype=float)
    out = {'n': int(len(deltas)), 'mean_delta': float(np.mean(deltas)),
           'n_model1_better': int((np.asarray(deltas) < 0).sum())}
    out['sign_p'] = (float(binomtest(int((d < 0).sum()), len(d)).pvalue)
                     if len(d) else 1.0)
    out['wilcoxon_p'] = float(wilcoxon(d).pvalue) if len(d) >= 6 else None
    return out
