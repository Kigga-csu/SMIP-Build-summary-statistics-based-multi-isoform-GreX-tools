import numpy as np
import pandas as pd
from typing import Optional, Dict, Any

try:
    import susieinf
except ImportError:
    susieinf = None

from .base import BaseModel

class SMIPSuSiEInf(BaseModel):
    """
    Summary-level SuSiE with Infinitesimal Effects (susie-inf).
    This model explicitly handles both sparse causal effects (L) and a polygenic 
    infinitesimal background (tau^2 > 0), bypassing the strict sparsity limits 
    of standard SuSiE for complex traits.
    
    Fits each isoform independently since susie-inf is a univariate method.
    """
    def __init__(self, L: int = 10, maxiter: int = 100, **kwargs):
        """
        Args:
            L: Maximum number of sparse causal effects to model
            maxiter: Maximum iterations for IBSS
            **kwargs: Additional parameters passed to susieinf.susie
        """
        super().__init__()
        self.L = L
        self.maxiter = maxiter
        self.kwargs = kwargs
        self.B_ = None
        self.pip_ = None
        self.alpha_ = None
        
    def fit(self, R: np.ndarray, C: np.ndarray, S: Optional[np.ndarray] = None, n: int = 1000, **kwargs) -> 'SMIPSuSiEInf':
        if susieinf is None:
            raise ImportError("The 'susieinf' package is required. Please install it from FinucaneLab/fine-mapping-inf.")

        if n is not None:
            self.n_ = int(n)   # enables BaseModel.score_summary adjusted-R² path

        p, q = C.shape
        self.B_ = np.zeros((p, q))
        self.pip_ = np.zeros((p, q))
        self.alpha_ = np.zeros((p, q))
        
        # In susie-inf:
        # z = X'y / sqrt(n)
        # LD = X'X / n
        # meansq = ||y||^2 / n
        
        # Convert our summary stats R and C to susieinf scale
        # We assume X and y were standardized.
        LD_susie = R  # LD matrix
        
        for k in range(q):
            # Extract z-scores for isoform k
            # C[:, k] = X'y / (n-1). 
            # To get X'y / sqrt(n), we multiply C by (n-1)/sqrt(n).
            z_k = C[:, k] * ((n - 1) / np.sqrt(n))
            
            # Since y is standardized, sum(y^2) = n - 1
            # meansq = ||y||^2 / n = (n - 1) / n
            meansq_k = (n - 1) / n
            
            try:
                res = susieinf.susie(
                    z=z_k,
                    meansq=meansq_k,
                    n=n,
                    L=self.L,
                    LD=LD_susie,
                    maxiter=self.maxiter,
                    verbose=False,
                    **self.kwargs
                )
                
                # res is a dict:
                # PIP: p x L matrix
                # mu: p x L matrix
                # alpha: length-p array of infinitesimal effects
                
                pip_mat = res['PIP']
                mu_mat = res['mu']
                alpha_vec = res['alpha']
                
                # Expected sparse effect for each SNP: sum over L effects
                expected_sparse = np.sum(pip_mat * mu_mat, axis=1)
                
                # Total effect = Sparse effects + Infinitesimal effects
                total_effect = expected_sparse + alpha_vec
                
                self.B_[:, k] = total_effect
                self.pip_[:, k] = np.max(pip_mat, axis=1)  # Max PIP across the L effects
                self.alpha_[:, k] = alpha_vec
                
            except Exception as e:
                print(f"Warning: susie-inf failed for isoform {k}: {e}")
                self.B_[:, k] = 0.0
                
        return self
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.B_ is None:
            raise ValueError("Model has not been fitted yet.")
        return X @ self.B_
