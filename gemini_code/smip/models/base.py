import numpy as np
from smip.objectives import residual_covariance

class BaseModel:
    def __init__(self):
        self.B_ = None
        self.Sigma_E_ = None
        
    def fit(self, R, C, S=None, **kwargs):
        raise NotImplementedError
        
    def predict_weights(self):
        return self.B_
        
    def score_summary(self, R, C, S):
        if self.B_ is None:
            raise ValueError("Model must be fitted before scoring.")
        Sigma_E = residual_covariance(self.B_, R, C, S)
        # Compute R2 and other metrics if needed
        return Sigma_E
        
    def get_params(self):
        return {}
