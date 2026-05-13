import numpy as np
from .base import BaseModel
from smip.optim import fit_sparse_group_fista

class SMIPSparseGroupOmega(BaseModel):
    def __init__(self, lambda_g=0.01, lambda_s=0.001, lambda_r=0.01, max_iter=5000, tol=1e-6):
        super().__init__()
        self.lambda_g = lambda_g
        self.lambda_s = lambda_s
        self.lambda_r = lambda_r
        self.max_iter = max_iter
        self.tol = tol
        self.diagnostics_ = {}
        
    def fit(self, R, C, S=None, Omega=None, warm_start=None, n=None, **kwargs):
        import warnings
        _n = n if n is not None else kwargs.get('n')
        self.n_ = _n

        if Omega is None:
            if S is not None:
                from smip.stats import shrink_covariance, safe_inverse_psd
                if _n is not None:
                    Sigma = shrink_covariance(S, method='oas', n=_n)
                else:
                    warnings.warn(
                        "n (sample size) not provided; falling back to diagonal shrinkage "
                        "for Omega initialization. Pass n=<int> to fit() for OAS shrinkage.",
                        RuntimeWarning, stacklevel=2,
                    )
                    Sigma = shrink_covariance(S, method='diagonal', eta=0.1)
                Omega = safe_inverse_psd(Sigma)
            else:
                Omega = np.eye(C.shape[1])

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

class SMIPSparseGroup(SMIPSparseGroupOmega):
    """
    SMIP sparse-group model. If S is provided, uses MRCE (Omega=S^-1).
    Otherwise, assumes independent isoforms (Omega = I).
    """
    def fit(self, R, C, S=None, warm_start=None, **kwargs):
        return super().fit(R, C, S=S, warm_start=warm_start, **kwargs)

class SMIPMVEnet(SMIPSparseGroupOmega):
    """
    SMIP-MVEnet. lambda_s = 0 and Omega = I.
    """
    def __init__(self, lambda_g=0.01, lambda_r=0.01, max_iter=5000, tol=1e-6):
        super().__init__(lambda_g=lambda_g, lambda_s=0.0, lambda_r=lambda_r, max_iter=max_iter, tol=tol)
        
    def fit(self, R, C, S=None, warm_start=None, **kwargs):
        K = C.shape[1]
        Omega = np.eye(K)
        return super().fit(R, C, S=S, Omega=Omega, warm_start=warm_start, **kwargs)
