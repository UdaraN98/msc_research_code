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
