from abc import ABC, abstractmethod
import pandas as pd
import numpy as np

class BaseModel(ABC):
    """
    Abstract base class for M5 baseline models.
    All models must implement fit and predict methods.
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.horizon = config.get('forecast', {}).get('horizon', 28)
        
    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        Train the model.
        
        Args:
            train_df: DataFrame containing the training data.
            val_df: Optional DataFrame for validation during training.
        """
        pass
        
    @abstractmethod
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate predictions.
        
        Args:
            test_df: DataFrame containing features/dates for the test period.
            
        Returns:
            pd.DataFrame with columns: ['series_id', 'level', 'date', 'point_forecast', 'lower', 'upper']
        """
        pass
        
    # TODO: SSM and Differentiable Reconciliation models will inherit from this base class
    # and override fit/predict. Differentiable reconciliation should accept the S matrix
    # as part of the architecture initialization.
