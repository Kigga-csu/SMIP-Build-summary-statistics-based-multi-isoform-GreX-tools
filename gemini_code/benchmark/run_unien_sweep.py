import os
import sys
import numpy as np
import pandas as pd
import itertools
from scipy.special import gammaln

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from smip.models.univariate import SummaryUnivariateElasticNet
from benchmark_smip_vs_isotwas import simulate_data, compute_f1

def compute_criteria(B_est, R, C, S, n, p):
    Sigma_E = S - C.T @ B_est - B_est.T @ C + B_est.T @ R @ B_est
    Sigma_E = 0.5 * (Sigma_E + Sigma_E.T)
    min_eig = np.min(np.linalg.eigvalsh(Sigma_E))
    if min_eig < 1e-12:
        Sigma_E += np.eye(Sigma_E.shape[0]) * (1e-12 - min_eig)
    log_det = np.linalg.slogdet(Sigma_E)[1]
    neg2_loglik = n * log_det
    df = np.sum(np.abs(B_est) > 1e-8)
    
    ebic_0_5 = neg2_loglik + df * np.log(n)
    if 0 < df < p:
        log_choose = gammaln(p + 1) - gammaln(df + 1) - gammaln(p - df + 1)
        ebic_0_5 += 2 * 0.5 * log_choose
    return ebic_0_5, df

def run_unien_sweep():
    X_train, Y_train, X_test, Y_test, B_true = simulate_data(
        n_train=400, n_test=100, p=500, n_tx=3, 
        p_s=0.0, p_c=0.02, h2g=0.05, seed=42
    )
    
    n, p = X_train.shape
    R = (X_train.T @ X_train) / (n - 1)
    C = (X_train.T @ Y_train) / (n - 1)
    S = (Y_train.T @ Y_train) / (n - 1)
    
    lam_en_grid = [0.1, 0.05, 0.01, 0.005]
    alpha_grid = [0.5, 1.0] # EN and Lasso
    
    results = []
    for ls, alpha in itertools.product(lam_en_grid, alpha_grid):
        ll1 = ls * alpha
        ll2 = ls * (1 - alpha)
        model = SummaryUnivariateElasticNet(lambda_l1=ll1, lambda_l2=ll2)
        try:
            model.fit(R, C, S=S, n=n)
            B_est = model.B_
            
            ebic_0_5, df = compute_criteria(B_est, R, C, S, n, p)
            Y_pred = X_test @ B_est
            
            # Raw R2 computation
            ss_tot = np.sum((Y_test - np.mean(Y_test, axis=0))**2)
            ss_res = np.sum((Y_test - Y_pred)**2)
            r2_raw = max(0.0, 1.0 - ss_res / ss_tot)
            
            f1 = compute_f1(B_true, B_est)
            
            results.append({
                'lambda_en': ls,
                'alpha': alpha,
                'df': df,
                'EBIC_0.5': ebic_0_5,
                'R2_Raw': r2_raw,
                'F1_Score': f1
            })
        except Exception as e:
            print(f"Failed: {e}")
            
    df_res = pd.DataFrame(results)
    print("\n--- Univariate (UniEN) Results ---")
    print(df_res.sort_values('EBIC_0.5').to_string(index=False, float_format='%.6f'))

if __name__ == "__main__":
    run_unien_sweep()
