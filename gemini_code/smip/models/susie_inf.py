import numpy as np
from typing import Optional
from .base import BaseModel

try:
    import susieinf
except ImportError:
    susieinf = None

class SMIPSuSiEInf(BaseModel):
    """
    Summary-level SuSiE with Infinitesimal Effects (susie-inf).
    Maps SMIP sufficient stats (C matrix) to Z-scores for Finucane Lab's susieinf package.
    """
    def __init__(self, L: int = 10, maxiter: int = 100, **kwargs):
        super().__init__()
        self.L = L
        self.maxiter = maxiter
        self.kwargs = kwargs
        self.B_ = None
        self.pip_ = None
        self.alpha_ = None
        
    def fit(self, R: np.ndarray, C: np.ndarray, S: Optional[np.ndarray] = None, n: int = 1000) -> 'SMIPSuSiEInf':
        if susieinf is None:
            raise ImportError("The 'susieinf' package is required. Please install it.")
            
        p, q = C.shape
        self.B_ = np.zeros((p, q))
        self.pip_ = np.zeros((p, q))
        self.alpha_ = np.zeros((p, q))
        
        LD_susie = R 
        
        for k in range(q):
            # Algebraic mapping: C = X'y/(n-1). susieinf needs z = X'y/sqrt(n)
            z_k = C[:, k] * ((n - 1) / np.sqrt(n))
            meansq_k = (n - 1) / n # standardized Y
            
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
                
                pip_mat = res['PIP']
                mu_mat = res['mu']
                alpha_vec = res['alpha']
                
                expected_sparse = np.sum(pip_mat * mu_mat, axis=1)
                total_effect = expected_sparse + alpha_vec
                
                self.B_[:, k] = total_effect
                self.pip_[:, k] = np.max(pip_mat, axis=1) 
                self.alpha_[:, k] = alpha_vec
                
            except Exception as e:
                print(f"Warning: susie-inf failed for isoform {k}: {e}")
                self.B_[:, k] = 0.0
                
        return self
