import numpy as np
from sklearn.covariance import graphical_lasso
from smip.optim import fit_sparse_group_fista
from gemini_code.smip.stats import shrink_covariance, safe_inverse_psd
from .base import BaseModel

class SMIPMRCE(BaseModel):
    """
    Alternating Summary MRCE model.
    Jointly estimates Sparse-Group weights B and precision matrix Omega.
    """
    def __init__(self, lambda_g=0.01, lambda_s=0.001, lambda_r=0.01, lambda_omega=0.01, max_iter_mrce=10, tol_mrce=1e-4, max_iter=5000, tol=1e-6):
        super().__init__()
        self.lambda_g = lambda_g
        self.lambda_s = lambda_s
        self.lambda_r = lambda_r
        self.lambda_omega = lambda_omega
        self.max_iter_mrce = max_iter_mrce
        self.tol_mrce = tol_mrce
        self.max_iter = max_iter
        self.tol = tol
        self.diagnostics_ = {}
        
    def fit(self, R, C, S, warm_start=None, **kwargs):
        K = S.shape[0]
        # Initial Omega via shrunk covariance
        Sigma_E = shrink_covariance(S, method='diagonal', eta=0.1)
        Omega = safe_inverse_psd(Sigma_E)
        
        B = np.zeros(C.shape) if warm_start is None else warm_start
        
        for iteration in range(self.max_iter_mrce):
            B_old = B.copy()
            Omega_old = Omega.copy()
            
            # Step 1: Update B using fixed-Omega sparse-group FISTA
            B, _, _ = fit_sparse_group_fista(
                R, C, Omega, 
                self.lambda_g, self.lambda_s, self.lambda_r,
                max_iter=self.max_iter, tol=self.tol, warm_start=B
            )
            
            # Step 2: Compute residual covariance using summary stats
            Sigma_E_raw = S - C.T @ B - B.T @ C + B.T @ (R @ B)
            Sigma_E_raw = 0.5 * (Sigma_E_raw + Sigma_E_raw.T)
            
            # Step 3: Update Omega using graphical lasso
            try:
                cov_, Omega = graphical_lasso(Sigma_E_raw, alpha=self.lambda_omega, max_iter=100)
            except Exception:
                Sigma_shrink = shrink_covariance(Sigma_E_raw, method='diagonal', eta=0.1)
                Omega = safe_inverse_psd(Sigma_shrink)
                
            b_diff = np.max(np.abs(B - B_old))
            o_diff = np.max(np.abs(Omega - Omega_old))
            if b_diff < self.tol_mrce and o_diff < self.tol_mrce:
                break
                
        self.B_ = B
        self.Omega_ = Omega
        self.diagnostics_['mrce_iterations'] = iteration + 1
        return self
        
    def get_params(self):
        return {
            "lambda_g": self.lambda_g,
            "lambda_s": self.lambda_s,
            "lambda_r": self.lambda_r,
            "lambda_omega": self.lambda_omega
        }
