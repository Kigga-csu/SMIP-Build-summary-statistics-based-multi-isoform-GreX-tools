import numpy as np
import pandas as pd
from itertools import product
from joblib import Parallel, delayed
import copy


# ── Public metric helpers ──────────────────────────────────────────────────────

def compute_ebic(B, Omega, R, C, S, n, gamma=0.5):
    """EBIC using the profile log-likelihood score log|Sigma_E(B)|. Omega is unused."""
    ebic, _, _ = ebic_score(B, R, C, S, n, gamma=gamma)
    return ebic


def compute_r2(B, R, S, epsilon=1e-12):
    """
    Per-response and mean R² from summary statistics (C-free proxy).

    Approximates R²_k as (B[:,k].T @ R @ B[:,k]) / S[k,k], i.e.
    the fraction of isoform variance captured by the SNP predictors.
    Clipped to [0, 1].

    Returns (r2_per_response, mean_r2).
    """
    q = B.shape[1]
    BRB = B.T @ R @ B
    r2_vec = np.array([
        BRB[k, k] / max(S[k, k], epsilon)
        for k in range(q)
    ])
    r2_vec = np.clip(r2_vec, 0.0, 1.0)
    return r2_vec, float(np.mean(r2_vec))


def compute_adjusted_r2(B, R, S, n, epsilon=1e-12):
    """
    Per-response and mean adjusted R² from summary statistics.

    adj_R²_k = 1 - (1 - R²_k) * (n - 1) / max(n - df_k - 1, 1)
    where df_k = number of non-zero entries in column k of B.

    Returns (adj_r2_per_response, mean_adj_r2).
    """
    r2_vec, _ = compute_r2(B, R, S, epsilon=epsilon)
    q = B.shape[1]
    adj_r2_vec = np.zeros(q)
    for k in range(q):
        df_k = int(np.sum(np.abs(B[:, k]) > 1e-10))
        denom = max(n - df_k - 1, 1)
        adj_r2_vec[k] = 1.0 - (1.0 - r2_vec[k]) * (n - 1) / denom
    adj_r2_vec = np.clip(adj_r2_vec, 0.0, 1.0)
    return adj_r2_vec, float(np.mean(adj_r2_vec))


# ── EBIC grid search for SparseGroup ──────────────────────────────────────────

def select_lambda_ebic(
    R, C, S, n,
    lambda_g_grid,
    lambda_s_grid,
    lambda_r=0.01,
    gamma=0.5,
    verbose=False,
):
    """
    EBIC grid search over (lambda_g, lambda_s) for SMIPSparseGroup.

    Returns
    -------
    best_model  : fitted SMIPSparseGroup
    best_params : dict with keys 'lambda_g', 'lambda_s', 'lambda_r'
    results_df  : pd.DataFrame sorted by EBIC (ascending)
    """
    from smip.models.smip_sg import SMIPSparseGroup

    best_ebic: float = np.inf
    best_params: dict = {}
    best_model = None
    rows: list[dict] = []

    for lg in sorted(lambda_g_grid, reverse=True):
        for ls in sorted(lambda_s_grid, reverse=True):
            model = SMIPSparseGroup(lambda_g=lg, lambda_s=ls, lambda_r=lambda_r)
            try:
                model.fit(R, C, S, n=n)
                B = model.B_
                ebic_val, ll_score, df = ebic_score(B, R, C, S, n, gamma=gamma)
                _, mean_r2 = _compute_r2_with_C(B, R, C, S)
                k = int(np.sum(np.abs(B) > 1e-10))
            except Exception:
                ebic_val = np.inf
                ll_score = np.nan
                df = np.nan
                mean_r2 = np.nan
                k = 0

            rows.append({
                "lambda_g":   lg,
                "lambda_s":   ls,
                "lambda_r":   lambda_r,
                "ebic":       round(float(ebic_val), 3),
                "ll_score":   round(float(ll_score), 4) if not np.isnan(ll_score) else np.nan,
                "df":         df,
                "mean_r2":    round(float(mean_r2), 4) if not np.isnan(mean_r2) else np.nan,
                "n_nonzero":  k,
            })

            if ebic_val < best_ebic:
                best_ebic   = ebic_val
                best_params = {"lambda_g": lg, "lambda_s": ls, "lambda_r": lambda_r}
                best_model  = model

            if verbose:
                print(f"  λ_g={lg:.4f}  λ_s={ls:.4f}  "
                      f"EBIC={ebic_val:>10.2f}  R²={mean_r2:.4f}  k={k}")

    results_df = (
        pd.DataFrame(rows)
        .sort_values("ebic")
        .reset_index(drop=True)
    )
    results_df.index.name = "rank"
    return best_model, best_params, results_df


# ── EBIC grid search for MRCE ─────────────────────────────────────────────────

def select_mrce_ebic(
    R, C, S, n,
    lambda_g_grid,
    lambda_s_grid,
    lambda_omega_grid,
    lambda_r=0.01,
    gamma=0.5,
    verbose=False,
):
    """
    EBIC grid search over (lambda_g, lambda_s, lambda_omega) for SMIPMRCE.

    Returns
    -------
    best_model  : fitted SMIPMRCE
    best_params : dict with keys 'lambda_g', 'lambda_s', 'lambda_r', 'lambda_omega'
    results_df  : pd.DataFrame sorted by EBIC (ascending)
    """
    from smip.models.smip_mrce import SMIPMRCE

    best_ebic: float = np.inf
    best_params: dict = {}
    best_model = None
    rows: list[dict] = []

    for lg in sorted(lambda_g_grid, reverse=True):
        for ls in sorted(lambda_s_grid, reverse=True):
            for lo in sorted(lambda_omega_grid, reverse=True):
                model = SMIPMRCE(lambda_g=lg, lambda_s=ls, lambda_r=lambda_r, lambda_omega=lo)
                try:
                    model.fit(R, C, S, n=n)
                    B = model.B_
                    ebic_val, ll_score, df = ebic_score(B, R, C, S, n, gamma=gamma)
                    _, mean_r2 = _compute_r2_with_C(B, R, C, S)
                    k = int(np.sum(np.abs(B) > 1e-10))
                except Exception:
                    ebic_val = np.inf
                    ll_score = np.nan
                    df = np.nan
                    mean_r2 = np.nan
                    k = 0

                rows.append({
                    "lambda_g":     lg,
                    "lambda_s":     ls,
                    "lambda_r":     lambda_r,
                    "lambda_omega": lo,
                    "ebic":         round(float(ebic_val), 3),
                    "ll_score":     round(float(ll_score), 4) if not np.isnan(ll_score) else np.nan,
                    "df":           df,
                    "mean_r2":      round(float(mean_r2), 4) if not np.isnan(mean_r2) else np.nan,
                    "n_nonzero":    k,
                })

                if ebic_val < best_ebic:
                    best_ebic   = ebic_val
                    best_params = {
                        "lambda_g": lg, "lambda_s": ls,
                        "lambda_r": lambda_r, "lambda_omega": lo,
                    }
                    best_model  = model

                if verbose:
                    print(f"  λ_g={lg:.4f}  λ_s={ls:.4f}  λ_ω={lo:.4f}  "
                          f"EBIC={ebic_val:>10.2f}  R²={mean_r2:.4f}  k={k}")

    results_df = (
        pd.DataFrame(rows)
        .sort_values("ebic")
        .reset_index(drop=True)
    )
    results_df.index.name = "rank"
    return best_model, best_params, results_df


# ── Multi-model comparison table ───────────────────────────────────────────────

def compare_models(R, C, S, n, models: dict, gamma=0.5):
    """
    Compare a dict of fitted models by EBIC, R², and sparsity.

    Parameters
    ----------
    models : dict[str, fitted_model]   Each model must expose .B_

    Returns
    -------
    pd.DataFrame  sorted by EBIC ascending (best model first)
    """
    rows: list[dict] = []
    for name, model in models.items():
        B = model.B_
        ebic_val, _, _ = ebic_score(B, R, C, S, n, gamma=gamma)
        _, mean_r2 = _compute_r2_with_C(B, R, C, S)
        _, mean_adj_r2 = _compute_adj_r2_with_C(B, R, C, S, n)
        k = int(np.sum(np.abs(B) > 1e-10))

        rows.append({
            "model":       name,
            "ebic":        round(float(ebic_val), 3),
            "mean_r2":     round(float(mean_r2), 4),
            "mean_adj_r2": round(float(mean_adj_r2), 4),
            "n_nonzero":   k,
        })

    return (
        pd.DataFrame(rows)
        .sort_values("ebic")
        .reset_index(drop=True)
    )


# ── Internal helpers (use full C for accurate R²) ─────────────────────────────

def _compute_r2_with_C(B, R, C, S, epsilon=1e-12):
    """Per-response and mean R² using full Sigma_E (needs C)."""
    Sigma_E = compute_sigma_e(B, R, C, S)
    q = S.shape[0]
    r2_vec = np.array([
        1.0 - max(Sigma_E[k, k], 0.0) / max(S[k, k], epsilon)
        for k in range(q)
    ])
    r2_vec = np.clip(r2_vec, 0.0, 1.0)
    return r2_vec, float(np.mean(r2_vec))


def _compute_adj_r2_with_C(B, R, C, S, n, epsilon=1e-12):
    """Per-response and mean adjusted R² using full Sigma_E."""
    r2_vec, _ = _compute_r2_with_C(B, R, C, S, epsilon=epsilon)
    q = B.shape[1]
    adj_r2_vec = np.zeros(q)
    for k in range(q):
        df_k = int(np.sum(np.abs(B[:, k]) > 1e-10))
        denom = max(n - df_k - 1, 1)
        adj_r2_vec[k] = 1.0 - (1.0 - r2_vec[k]) * (n - 1) / denom
    adj_r2_vec = np.clip(adj_r2_vec, 0.0, 1.0)
    return adj_r2_vec, float(np.mean(adj_r2_vec))

def compute_sigma_e(B, R, C, S):
    """Computes the summary residual covariance matrix."""
    Sigma_E = S - C.T @ B - B.T @ C + B.T @ R @ B
    return 0.5 * (Sigma_E + Sigma_E.T)

def ebic_score(B, R, C, S, n, gamma=0.5, df_method="row"):
    """
    Computes the Extended Bayesian Information Criterion (EBIC) for summary statistics.

    Uses the profile log-likelihood score = log|Sigma_E(B)| with a two-stage PSD guard:
      1. If min eigenvalue of Sigma_E < -1e-10 (not PSD): return (+inf, nan, 0).
      2. If slogdet sign <= 0 (singular or numerical issue): return (+inf, nan, 0).
    This avoids the bias introduced by epsilon*I regularization and correctly
    penalises models that produce non-PSD residual covariances.

    Parameters
    ----------
    B : np.ndarray (p, q) — estimated weight matrix
    R : np.ndarray (p, p) — LD matrix
    C : np.ndarray (p, q) — summary cross-product matrix
    S : np.ndarray (q, q) — response covariance matrix
    n : int               — sample size
    gamma : float         — EBIC penalty modifier [0.5]; 0=BIC, 0.5=EBIC (Chen 2008)
    df_method : str       — 'element': count |B_jk|>1e-8; 'row': nonzero rows × q

    Returns
    -------
    ebic : float
    score_likelihood : float  — log|Sigma_E| (nan if not PSD)
    df : int                  — effective degrees of freedom
    """
    p, q = B.shape

    Sigma_E = compute_sigma_e(B, R, C, S)

    # ── Two-stage PSD guard (B5 fix) ─────────────────────────────────────────
    min_eig = float(np.linalg.eigvalsh(Sigma_E).min())
    if min_eig < -1e-10:
        return np.inf, np.nan, 0

    sign, logdet = np.linalg.slogdet(Sigma_E)
    if sign <= 0:
        return np.inf, np.nan, 0

    score = logdet

    # ── Degrees of freedom (B2 fix: tolerance-based, not exact float equality) ─
    _TOL = 1e-8
    if df_method == "element":
        df = int(np.sum(np.abs(B) > _TOL))
    elif df_method == "row":
        nonzero_rows = int(np.sum(np.any(np.abs(B) > _TOL, axis=1)))
        df = nonzero_rows * q
    else:
        df = int(np.sum(np.abs(B) > _TOL))

    pq = max(p * q, 1)
    ebic = n * score + np.log(n) * df + 2 * gamma * np.log(pq) * df

    return ebic, score, df

def generate_dynamic_grid(C, S=None, model_type="univariate", n_points=100, min_ratio=1e-3):
    """
    Generates a SUMMIT-style dynamic, log-spaced hyperparameter grid based on precise KKT bounds.
    """
    if model_type == "univariate":
        # Univariate: lambda_max = max(|C|)
        lambda_max = np.max(np.abs(C))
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
        # Sparse-Group KKT bounds
        lambda_g_max = np.max(np.linalg.norm(C, axis=1))
        lambda_s_max = np.max(np.abs(C))
        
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
        # MRCE requires bounds for B (Sparse-Group) and Omega (Graphical Lasso)
        lambda_g_max = np.max(np.linalg.norm(C, axis=1))
        lambda_s_max = np.max(np.abs(C))
        
        if S is not None:
            S_off = S.copy()
            np.fill_diagonal(S_off, 0)
            lambda_o_max = np.max(np.abs(S_off))
            if lambda_o_max == 0:
                lambda_o_max = 1.0
        else:
            lambda_o_max = 1.0
            
        lambda_path = np.exp(np.linspace(np.log(lambda_g_max), np.log(lambda_g_max * min_ratio), n_points))
        omega_path = np.exp(np.linspace(np.log(lambda_o_max), np.log(lambda_o_max * 1e-2), 5))
        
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

def _fit_elastic_net_col_ss(R, c, lambda_l1, lambda_l2, max_iter=2000, tol=1e-8):
    """
    Coordinate descent elastic net on summary statistics for a single response column.

    Solves: min_b  (1/2) b'Rb - c'b + lambda_l1*||b||_1 + (lambda_l2/2)*||b||^2

    Parameters
    ----------
    R         : (p, p) LD matrix (symmetric, PSD)
    c         : (p,) cross-product vector C[:,k]
    lambda_l1 : L1 penalty (= lambda_refine * alpha)
    lambda_l2 : L2 penalty (= lambda_refine * (1 - alpha))

    Returns
    -------
    b : (p,) coefficient vector
    """
    p = R.shape[0]
    b = np.zeros(p)
    diag_R = np.diag(R).copy()
    denom = diag_R + lambda_l2

    for _ in range(max_iter):
        b_old = b.copy()
        for j in range(p):
            # partial residual for coordinate j
            rho_j = c[j] - (R[j, :] @ b - R[j, j] * b[j])
            if lambda_l1 == 0.0:
                b[j] = rho_j / denom[j]
            else:
                b[j] = np.sign(rho_j) * max(abs(rho_j) - lambda_l1, 0.0) / denom[j]
        if np.max(np.abs(b - b_old)) < tol:
            break
    return b


class SummaryGridSearchCV:
    """
    Exhaustive search over specified parameter values for SMIP estimators
    using EBIC (Summary statistics criterion) without needing individual-level CV.
    """
    def __init__(self, estimator, param_grid=None, mode="fixed", n_jobs=1, gamma=0.5,
                 df_method="row", n_points=100, decoupled_stage2=False,
                 alpha_refine=None, lambda_refine=0.001):
        self.estimator = estimator
        self.param_grid = param_grid
        self.mode = mode  # 'fixed' or 'auto'
        self.n_jobs = n_jobs
        self.gamma = gamma
        self.df_method = df_method
        self.n_points = n_points
        self.decoupled_stage2 = decoupled_stage2
        self.alpha_refine = alpha_refine if alpha_refine is not None else [0, 0.2, 0.5, 0.7, 1.0]
        self.lambda_refine = lambda_refine

        self.best_estimator_ = None
        self.best_params_ = None
        self.best_score_ = np.inf
        self.cv_results_ = []
        
    def _create_param_combinations(self, C, S=None):
        if self.mode == "fixed":
            # Standard dictionary grid product
            keys = list(self.param_grid.keys())
            values = list(self.param_grid.values())
            combinations = []
            for instance in product(*values):
                combinations.append(dict(zip(keys, instance)))
            return combinations
        elif self.mode == "auto":
            # Dynamic path generation based on C and S
            from smip.models.univariate import SummaryUnivariateElasticNet
            from smip.models.smip_mrce import SMIPMRCE
            from smip.models.smip_sg import SMIPSparseGroup
            if isinstance(self.estimator, SummaryUnivariateElasticNet):
                return generate_dynamic_grid(C, S=S, model_type="univariate", n_points=self.n_points)
            elif isinstance(self.estimator, SMIPMRCE):
                return generate_dynamic_grid(C, S=S, model_type="mrce", n_points=self.n_points)
            else:
                return generate_dynamic_grid(C, S=S, model_type="sparse_group", n_points=self.n_points)
        else:
            raise ValueError("mode must be 'fixed' or 'auto'")

    def fit(self, R, C, S, n, **fit_kwargs):
        """
        Run fit with all sets of parameters.
        """
        param_combinations = self._create_param_combinations(C, S=S)
        results = []
        
        for params in param_combinations:
            # Clone estimator and set params
            model = copy.deepcopy(self.estimator)
            for k, v in params.items():
                setattr(model, k, v)
                
            try:
                # Fit model
                model.fit(R, C, S=S, n=n, **fit_kwargs)
                B_est = model.B_
                
                # Evaluate EBIC
                ebic, ll_score, df = ebic_score(B_est, R, C, S, n, gamma=self.gamma, df_method=self.df_method)
                
            except Exception as e:
                # If a model crashes with a set of parameters, assign infinity score
                ebic = np.inf
                ll_score = np.nan
                df = np.nan
                
            res = {
                'params': params,
                'ebic': ebic,
                'likelihood_score': ll_score,
                'df': df
            }
            results.append(res)
            
            # Keep track of best
            if ebic < self.best_score_:
                self.best_score_ = ebic
                self.best_params_ = params
                self.best_estimator_ = model
                
        self.cv_results_ = pd.DataFrame(results)
        
        # --- Stage 2: Post-SGL Decoupled Elastic Net (Relaxed SGL) ---
        if getattr(self, 'decoupled_stage2', False) and self.best_estimator_ is not None:
            B_stage1 = self.best_estimator_.B_
            p, q = B_stage1.shape

            # 1. Identify global active set across all isoforms (support recovery)
            active_idx = np.where(np.any(np.abs(B_stage1) > 1e-8, axis=1))[0]

            if len(active_idx) > 0:
                R_act = R[np.ix_(active_idx, active_idx)]
                C_act = C[active_idx, :]
                n_act = len(active_idx)

                best_ebic_s2 = np.inf
                best_B_s2 = None

                # 2. Elastic net per column, grid search over alpha_refine
                for alpha in self.alpha_refine:
                    ll1 = self.lambda_refine * alpha
                    ll2 = self.lambda_refine * (1.0 - alpha)

                    B_cand = np.zeros((p, q))
                    for k in range(q):
                        b_k = _fit_elastic_net_col_ss(R_act, C_act[:, k], ll1, ll2)
                        B_cand[active_idx, k] = b_k

                    ebic_cand, _, _ = ebic_score(
                        B_cand, R, C, S, n,
                        gamma=self.gamma, df_method=self.df_method
                    )
                    if ebic_cand < best_ebic_s2:
                        best_ebic_s2 = ebic_cand
                        best_B_s2 = B_cand

                # 3. Update estimator with best Stage 2 solution
                if best_B_s2 is not None:
                    self.best_estimator_.B_ = best_B_s2
                    self.best_score_ = best_ebic_s2

        return self
