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
        """
        Returns summary goodness-of-fit metrics after fitting.

        R² per trait: diag(B^T R B) / diag(S)  — genetic variance fraction.
        n_nonzero_snps: number of rows of B with at least one nonzero entry.
        """
        if self.B_ is None:
            raise ValueError("Model must be fitted before scoring.")
        B = self.B_
        genetic_var = np.diag(B.T @ R @ B)   # K-vector: Var(XB_k)
        total_var = np.diag(S)                # K-vector: Var(Y_k)
        r2 = np.where(total_var > 1e-12, genetic_var / total_var, 0.0)
        return {
            "r2_per_trait": r2,
            "mean_r2": float(np.mean(r2)),
            "n_nonzero_snps": int(np.sum(np.any(B != 0, axis=1))),
        }

    def get_params(self):
        return {}
