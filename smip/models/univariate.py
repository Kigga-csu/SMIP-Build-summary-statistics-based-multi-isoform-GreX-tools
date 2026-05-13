import numpy as np
from .base import BaseModel

def soft_threshold(z, alpha):
    return np.sign(z) * np.maximum(np.abs(z) - alpha, 0)

def fit_summary_elastic_net(R, c, lambda_l1, lambda_l2, max_iter=1000, tol=1e-6):
    """
    Coordinate descent for summary elastic net.
    min_b 0.5 b^T R b - b^T c + lambda_1 ||b||_1 + 0.5 lambda_2 ||b||_2^2
    """
    p = len(c)
    b = np.zeros(p)
    R_diag = np.diag(R)
    
    for _ in range(max_iter):
        b_old = b.copy()
        for j in range(p):
            # z_j = c_j - sum_{l != j} R_jl b_l
            z_j = c[j] - np.dot(R[j, :], b) + R[j, j] * b[j]
            b[j] = soft_threshold(z_j, lambda_l1) / (R_diag[j] + lambda_l2)
            
        if np.max(np.abs(b - b_old)) < tol:
            break
            
    return b

class SummaryUnivariateElasticNet(BaseModel):
    def __init__(self, lambda_l1=0.0, lambda_l2=0.0):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        
    def fit(self, R, C, S=None, **kwargs):
        p, K = C.shape
        self.B_ = np.zeros((p, K))
        
        for k in range(K):
            if self.lambda_l1 == 0:
                # Ridge closed form
                self.B_[:, k] = np.linalg.solve(R + self.lambda_l2 * np.eye(p), C[:, k])
            else:
                # Coordinate descent
                self.B_[:, k] = fit_summary_elastic_net(R, C[:, k], self.lambda_l1, self.lambda_l2)
                
        return self
        
    def get_params(self):
        return {"lambda_l1": self.lambda_l1, "lambda_l2": self.lambda_l2}
