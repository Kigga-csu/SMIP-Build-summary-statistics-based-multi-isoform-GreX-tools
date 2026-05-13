import numpy as np
from .base import BaseModel
from smip.optim import fit_sparse_group_fista

class SMIPSparseGroup(BaseModel):
    """
    Pure Sparse-Group model.
    Enforces Omega = I to act strictly as a multi-task baseline without environmental confounding correction.
    """
    def __init__(self, lambda_g=0.01, lambda_s=0.001, lambda_r=0.01, max_iter=5000, tol=1e-6):
        super().__init__()
        self.lambda_g = lambda_g
        self.lambda_s = lambda_s
        self.lambda_r = lambda_r
        self.max_iter = max_iter
        self.tol = tol
        self.diagnostics_ = {}
        
    def fit(self, R, C, S=None, warm_start=None, **kwargs):
        K = C.shape[1]
        Omega = np.eye(K) # Strict isolation
                
        self.B_, trace, self.diagnostics_ = fit_sparse_group_fista(
            R, C, Omega, 
            self.lambda_g, self.lambda_s, self.lambda_r,
            max_iter=self.max_iter, tol=self.tol, warm_start=warm_start
        )
        return self
        
    def get_params(self):
        return {
            "lambda_g": self.lambda_g,
            "lambda_s": self.lambda_s,
            "lambda_r": self.lambda_r
        }
