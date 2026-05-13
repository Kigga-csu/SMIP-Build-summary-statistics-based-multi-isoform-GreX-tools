import numpy as np
from sklearn.covariance import graphical_lasso
from smip.models.smip_sg import SMIPSparseGroupOmega
from smip.stats import shrink_covariance, safe_inverse_psd

class SMIPMRCE(SMIPSparseGroupOmega):
    """
    Alternating Summary MRCE model.
    Jointly estimates Sparse-Group weights B and precision matrix Omega.
    """
    def __init__(self, lambda_g=0.01, lambda_s=0.001, lambda_r=0.01, lambda_omega=0.01, max_iter_mrce=10, tol_mrce=1e-4, max_iter=5000, tol=1e-6):
        super().__init__(lambda_g=lambda_g, lambda_s=lambda_s, lambda_r=lambda_r, max_iter=max_iter, tol=tol)
        self.lambda_omega = lambda_omega
        self.max_iter_mrce = max_iter_mrce
        self.tol_mrce = tol_mrce
        
    def fit(self, R, C, S, warm_start=None, n=None, **kwargs):
        import warnings
        _n = n if n is not None else kwargs.get('n')
        self.n_ = _n
        K = S.shape[0]

        # Initial Omega — OAS if n is available, diagonal fallback otherwise
        if _n is not None:
            Sigma_init = shrink_covariance(S, method='oas', n=_n)
        else:
            warnings.warn(
                "n (sample size) not provided; falling back to diagonal shrinkage "
                "for initial Omega in MRCE. Pass n=<int> to fit() for OAS shrinkage.",
                RuntimeWarning, stacklevel=2,
            )
            Sigma_init = shrink_covariance(S, method='diagonal', eta=0.1)
        Omega = safe_inverse_psd(Sigma_init)
        
        B = np.zeros(C.shape) if warm_start is None else warm_start
        
        for iteration in range(self.max_iter_mrce):
            B_old = B.copy()
            Omega_old = Omega.copy()
            
            # Step 1: Update B using fixed-Omega sparse-group FISTA
            super().fit(R, C, S=None, Omega=Omega, warm_start=B, n=_n)
            B = self.B_
            
            # Step 2: Compute residual covariance
            # Sigma_E = S - C^T B - B^T C + B^T R B
            Sigma_E_raw = S - C.T @ B - B.T @ C + B.T @ (R @ B)
            Sigma_E_raw = 0.5 * (Sigma_E_raw + Sigma_E_raw.T)
            
            # Step 3: Update Omega using graphical lasso
            try:
                # graphical_lasso returns (covariance, precision)
                cov_, Omega = graphical_lasso(Sigma_E_raw, alpha=self.lambda_omega, max_iter=100)
            except Exception as e:
                # print(f"[MRCE Warning] GraphicalLasso failed: {e}. Falling back to safe_inverse_psd.")
                Sigma_shrink = shrink_covariance(Sigma_E_raw, method='diagonal', eta=0.1)
                Omega = safe_inverse_psd(Sigma_shrink)
                
            # Check convergence
            b_diff = np.max(np.abs(B - B_old))
            o_diff = np.max(np.abs(Omega - Omega_old))
            if b_diff < self.tol_mrce and o_diff < self.tol_mrce:
                break
                
        self.B_ = B
        self.Omega_ = Omega
        self.diagnostics_['mrce_iterations'] = iteration + 1
        return self
        
    def get_params(self):
        params = super().get_params()
        params.update({
            "lambda_omega": self.lambda_omega,
            "max_iter_mrce": self.max_iter_mrce,
            "tol_mrce": self.tol_mrce
        })
        return params
