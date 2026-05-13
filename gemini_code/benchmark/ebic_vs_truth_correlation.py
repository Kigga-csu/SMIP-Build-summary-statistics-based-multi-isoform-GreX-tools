import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import itertools
from scipy.special import gammaln

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from smip.models.smip_sg import SMIPSparseGroup
from smip.selection import ebic_score
from benchmark_smip_vs_isotwas import simulate_data, compute_f1, calc_adj_r2

def compute_criteria(B_est, R, C, S, n, p, gamma=1.0):
    """Compute AIC, BIC, and EBIC manually for a given B_est."""
    # 1. Residual Covariance
    Sigma_E = S - C.T @ B_est - B_est.T @ C + B_est.T @ R @ B_est
    Sigma_E = 0.5 * (Sigma_E + Sigma_E.T)
    
    # Add small ridge to ensure positive definiteness
    min_eig = np.min(np.linalg.eigvalsh(Sigma_E))
    if min_eig < 1e-12:
        Sigma_E += np.eye(Sigma_E.shape[0]) * (1e-12 - min_eig)
        
    log_det = np.linalg.slogdet(Sigma_E)[1]
    neg2_loglik = n * log_det
    
    # 2. Degrees of Freedom (Corrected Generalized Degrees of Freedom for Group Lasso)
    df = int(np.sum(np.any(np.abs(B_est) > 1e-8, axis=1)))
    
    # 3. Penalties
    aic = neg2_loglik + 2 * df
    bic = neg2_loglik + df * np.log(n)
    
    # EBIC penalty: 2 * gamma * ln( p CHOOSE df )
    if df == 0 or df >= p:
        log_choose = 0
    else:
        log_choose = gammaln(p + 1) - gammaln(df + 1) - gammaln(p - df + 1)
        
    ebic_0_5 = bic + 2 * 0.5 * log_choose
    ebic_1_0 = bic + 2 * 1.0 * log_choose
    
    return aic, bic, ebic_0_5, ebic_1_0, df

def run_grid_sweep():
    # Simulate Mayo-like data (Zero Pleiotropy, Weak Heritability)
    print("Simulating Data...")
    X_train, Y_train, X_test, Y_test, B_true = simulate_data(
        n_train=400, n_test=100, p=500, n_tx=3, 
        p_s=0.0, p_c=0.02, h2g=0.05, seed=42
    )
    
    n, p = X_train.shape
    R = (X_train.T @ X_train) / (n - 1)
    C = (X_train.T @ Y_train) / (n - 1)
    S = (Y_train.T @ Y_train) / (n - 1)
    
    # Grids
    lam_g_grid = [0.2, 0.1, 0.05, 0.01, 0.005]
    lam_s_grid = [0.1, 0.05, 0.01, 0.005, 0.0]
    lam_r = 0.01
    
    results = []
    
    total = len(lam_g_grid) * len(lam_s_grid)
    idx = 0
    print(f"Sweeping {total} SG parameter combinations...")
    
    for lg, ls in itertools.product(lam_g_grid, lam_s_grid):
        idx += 1
        print(f"[{idx}/{total}] lg={lg}, ls={ls}")
        
        # Fit model
        model = SMIPSparseGroup(lambda_g=lg, lambda_s=ls, lambda_r=lam_r, max_iter=2000)
        try:
            model.fit(R, C, S=None, n=n)
            B_est = model.B_
            
            # Theoretical Criteria
            aic, bic, ebic_0_5, ebic_1_0, df = compute_criteria(B_est, R, C, S, n, p)
            
            # Ground Truth Performance
            Y_pred = X_test @ B_est
            adj_r2 = calc_adj_r2(Y_test, Y_pred, B_est)
            f1 = compute_f1(B_true, B_est)
            
            ss_tot = np.sum((Y_test - np.mean(Y_test, axis=0))**2)
            ss_res = np.sum((Y_test - Y_pred)**2)
            r2_raw = 1.0 - ss_res / ss_tot
            
            results.append({
                'lambda_g': lg,
                'lambda_s': ls,
                'df': df,
                'AIC': aic,
                'BIC': bic,
                'EBIC_0.5': ebic_0_5,
                'EBIC_1.0': ebic_1_0,
                'R2_Raw': r2_raw,
                'Adj_R2': adj_r2,
                'F1_Score': f1
            })
        except Exception as e:
            print(f"Failed for lg={lg}, ls={ls}: {e}")
            
    df_res = pd.DataFrame(results)
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_ebic_smip.csv")
    df_res.to_csv(out_path, index=False)
    
    # Compute correlations
    print("\n" + "="*50)
    print("Pearson Correlation with Ground Truth Metrics")
    print("="*50)
    
    criteria = ['AIC', 'BIC', 'EBIC_0.5', 'EBIC_1.0']
    metrics = ['Adj_R2', 'F1_Score']
    
    for metric in metrics:
        print(f"\nCorrelation with {metric} (Higher is better, so we want HIGH NEGATIVE correlation with Criteria):")
        for crit in criteria:
            # We want the criteria to be LOW when metric is HIGH, so correlation should be negative.
            corr, pval = pearsonr(df_res[crit], df_res[metric])
            print(f"  {crit:10s}: r = {corr:+.4f} (p = {pval:.2e})")

if __name__ == "__main__":
    run_grid_sweep()
