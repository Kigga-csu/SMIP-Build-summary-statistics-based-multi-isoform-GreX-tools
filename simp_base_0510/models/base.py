import numpy as np
from smip.objectives import residual_covariance

class BaseModel:
    def __init__(self):
        self.B_ = None
        self.Sigma_E_ = None
        self.n_ = None   # sample size; set by fit() if n is passed

    def fit(self, R, C, S=None, **kwargs):
        raise NotImplementedError

    def predict_weights(self):
        return self.B_

    def score_summary(self, R, C, S, n=None):
        """
        Returns summary goodness-of-fit metrics after fitting.

        R²_res per trait: 1 - diag(Sigma_E) / diag(S)  — residual-based, correct.
        R²_adj per trait: isoTWAS formula = 1 - (1-R²)(n-1)/(n-2), returned only
            when n is known (passed here or stored as self.n_ by fit()).
        n_nonzero_snps: rows of B with ||B_j|| > 1e-8.
        """
        if self.B_ is None:
            raise ValueError("Model must be fitted before scoring.")
        B = self.B_
        _n = n if n is not None else self.n_

        Sigma_E = residual_covariance(B, R, C, S)
        total_var = np.diag(S)

        # R²_res = 1 - diag(Sigma_E) / diag(S), clipped to [0, 1]
        r2 = np.where(
            total_var > 1e-12,
            1.0 - np.diag(Sigma_E) / total_var,
            0.0,
        )
        r2 = np.clip(r2, 0.0, 1.0)

        result = {
            "r2_per_trait": r2,
            "mean_r2": float(np.mean(r2)),
            "n_nonzero_snps": int(np.sum(np.any(np.abs(B) > 1e-8, axis=1))),
        }

        # Adjusted R² — isoTWAS formula: treats GReX as one composite predictor
        # R²_adj_k = 1 - (1 - R²_k)(n - 1) / (n - 2)
        if _n is not None and _n > 2:
            r2_adj = 1.0 - (1.0 - r2) * (_n - 1) / (_n - 2)
            r2_adj = np.clip(r2_adj, 0.0, 1.0)
            result["r2_adj_per_trait"] = r2_adj
            result["mean_r2_adj"] = float(np.mean(r2_adj))

        return result

    def get_params(self):
        return {}
