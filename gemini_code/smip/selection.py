import numpy as np
import pandas as pd
from itertools import product
import copy

def compute_sigma_e(B, R, C, S):
    """Computes the summary residual covariance matrix."""
    Sigma_E = S - C.T @ B - B.T @ C + B.T @ R @ B
    return 0.5 * (Sigma_E + Sigma_E.T)

def ebic_score(B, R, C, S, n, gamma=1.0, epsilon=1e-6, df_method="element"):
    """
    Computes the Extended Bayesian Information Criterion (EBIC) from summary statistics.
    Includes numerical protection against singular Sigma_E.
    """
    p, q = B.shape
    Sigma_E = compute_sigma_e(B, R, C, S)
    
    # Compute logdet safely
    sign, logdet = np.linalg.slogdet(Sigma_E + epsilon * np.eye(q))
    if sign <= 0:
        logdet = np.inf # Penalize invalid PSD matrices heavily
        
    score = logdet
    
    # Degrees of freedom calculation
    if df_method == "element":
        df = np.sum(np.abs(B) > 1e-10)
    elif df_method == "row":
        nonzero_rows = np.sum(np.any(np.abs(B) > 1e-10, axis=1))
        df = nonzero_rows * q
    else:
        df = np.sum(np.abs(B) > 1e-10)
        
    pq = max(p * q, 1)
    
    # EBIC formula
    ebic = n * score + np.log(n) * df + 2 * gamma * np.log(pq) * df
    return ebic, score, df

def generate_dynamic_grid(C, S=None, model_type="sparse_group", n_points=100, min_ratio=1e-3):
    """
    Generates a SUMMIT-style dynamic, log-spaced hyperparameter grid based on precise KKT bounds.
    """
    if model_type == "univariate":
        lambda_max = np.max(np.abs(C))
        if lambda_max == 0: lambda_max = 1.0
        lambda_min = lambda_max * min_ratio
        lambda_path = np.exp(np.linspace(np.log(lambda_max), np.log(lambda_min), n_points))
        
        alphas = [1.0, 0.5]
        combinations = []
        for lam in lambda_path:
            for alpha in alphas:
                combinations.append({
                    'lambda_l1': lam * alpha,
                    'lambda_l2': lam * (1 - alpha)
                })
        return combinations
        
    elif model_type == "sparse_group":
        # KKT bound for group lasso penalty
        lambda_g_max = np.max(np.linalg.norm(C, axis=1))
        lambda_s_max = np.max(np.abs(C))
        if lambda_g_max == 0: lambda_g_max = 1.0
        if lambda_s_max == 0: lambda_s_max = 1.0
        
        lambda_path = np.exp(np.linspace(np.log(lambda_g_max), np.log(lambda_g_max * min_ratio), n_points))
        
        mixings = [
            {'wg': 0.8, 'ws': 0.2}, # Group dominant
            {'wg': 0.2, 'ws': 0.8}, # Sparse dominant
            {'wg': 0.5, 'ws': 0.5}  # Balanced
        ]
        
        combinations = []
        for lam in lambda_path:
            for mix in mixings:
                combinations.append({
                    'lambda_g': lam * mix['wg'],
                    'lambda_s': lam * mix['ws'] * (lambda_s_max / lambda_g_max),
                    'lambda_r': 0.01
                })
        return combinations
        
    elif model_type == "mrce":
        lambda_g_max = np.max(np.linalg.norm(C, axis=1))
        lambda_s_max = np.max(np.abs(C))
        if lambda_g_max == 0: lambda_g_max = 1.0
        if lambda_s_max == 0: lambda_s_max = 1.0
        
        if S is not None:
            S_off = S.copy()
            np.fill_diagonal(S_off, 0)
            lambda_o_max = np.max(np.abs(S_off))
            if lambda_o_max == 0:
                lambda_o_max = 1.0
        else:
            lambda_o_max = 1.0
            
        lambda_path = np.exp(np.linspace(np.log(lambda_g_max), np.log(lambda_g_max * min_ratio), n_points))
        omega_path = np.exp(np.linspace(np.log(lambda_o_max), np.log(lambda_o_max * 1e-2), 3)) # Fewer points for Omega to save time
        
        combinations = []
        for lam in lambda_path:
            for lam_o in omega_path:
                combinations.append({
                    'lambda_g': lam * 0.5,
                    'lambda_s': lam * 0.5 * (lambda_s_max / lambda_g_max),
                    'lambda_r': 0.01,
                    'lambda_omega': lam_o
                })
        return combinations
    else:
        raise ValueError("Unknown model_type for dynamic grid.")

class SummaryGridSearchCV:
    """
    Exhaustive parameter search utilizing EBIC without individual-level validation data.
    """
    def __init__(self, estimator, param_grid=None, mode="auto", gamma=0.5, df_method="element", n_points=50):
        self.estimator = estimator
        self.param_grid = param_grid
        self.mode = mode 
        self.gamma = gamma
        self.df_method = df_method
        self.n_points = n_points
        
        self.best_estimator_ = None
        self.best_params_ = None
        self.best_score_ = np.inf
        self.cv_results_ = []
        
    def _create_param_combinations(self, C, S=None):
        if self.mode == "fixed" and self.param_grid is not None:
            keys = list(self.param_grid.keys())
            values = list(self.param_grid.values())
            return [dict(zip(keys, instance)) for instance in product(*values)]
        elif self.mode == "auto":
            # Determine type of estimator
            est_name = self.estimator.__class__.__name__
            if "Univariate" in est_name:
                mtype = "univariate"
            elif "MRCE" in est_name:
                mtype = "mrce"
            else:
                mtype = "sparse_group"
            return generate_dynamic_grid(C, S=S, model_type=mtype, n_points=self.n_points)
        else:
            raise ValueError("mode must be 'fixed' or 'auto'")

    def fit(self, R, C, S=None, n=1000, **fit_kwargs):
        param_combinations = self._create_param_combinations(C, S=S)
        results = []
        
        for params in param_combinations:
            model = copy.deepcopy(self.estimator)
            for k, v in params.items():
                setattr(model, k, v)
                
            try:
                if S is not None:
                    model.fit(R, C, S=S, **fit_kwargs)
                else:
                    model.fit(R, C, **fit_kwargs)
                    
                B_est = model.B_
                # Need a mock S if none provided, but we assume S is always provided for multivariate
                S_eval = S if S is not None else np.eye(C.shape[1]) 
                ebic, ll_score, df = ebic_score(B_est, R, C, S_eval, n, gamma=self.gamma, df_method=self.df_method)
                
            except Exception as e:
                ebic, ll_score, df = np.inf, np.nan, np.nan
                
            res = {'params': params, 'ebic': ebic, 'likelihood_score': ll_score, 'df': df}
            results.append(res)
            
            if ebic < self.best_score_:
                self.best_score_ = ebic
                self.best_params_ = params
                self.best_estimator_ = model
                
        self.cv_results_ = pd.DataFrame(results)
        return self
