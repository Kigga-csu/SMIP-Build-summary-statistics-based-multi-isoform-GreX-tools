import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import time
import subprocess

from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup
from smip.models.smip_mrce import SMIPMRCE
from smip.models.smip_msusie import SMIPMSuSiE
from smip.selection import SummaryGridSearchCV

def generate_ar1_ld(p, rho=0.5):
    """Generate an AR(1) correlation matrix for LD."""
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx)

def simulate_data(n_train=500, n_test=500, p=500, n_tx=3, 
                  p_c=0.01, p_s=0.5, h2g=0.1, sigma_h=0.1, seed=None):
    if seed is not None:
        np.random.seed(seed)
        
    # 1. Genotypes (X) with AR(1) LD
    Sigma_LD = generate_ar1_ld(p, rho=0.5)
    X_train = np.random.multivariate_normal(np.zeros(p), Sigma_LD, n_train)
    X_test = np.random.multivariate_normal(np.zeros(p), Sigma_LD, n_test)
    
    # Standardize X
    X_train = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0, ddof=1)
    X_test = (X_test - X_test.mean(axis=0)) / X_test.std(axis=0, ddof=1)
    
    # 2. Causal Architecture (B)
    B_true = np.zeros((p, n_tx))
    n_q = max(1, int(p_c * p))
    n_shared = int(p_s * n_q)
    
    shared_idx = np.random.choice(p, n_shared, replace=False) if n_shared > 0 else np.array([], dtype=int)
    remaining_idx = np.setdiff1d(np.arange(p), shared_idx)
    
    for k in range(n_tx):
        n_specific = n_q - n_shared
        specific_idx = np.random.choice(remaining_idx, n_specific, replace=False) if n_specific > 0 else np.array([], dtype=int)
        
        causal_idx = np.concatenate([shared_idx, specific_idx]).astype(int)
        
        # Effect sizes from N(0, h2g / n_q)
        effects = np.random.normal(0, np.sqrt(h2g / n_q), len(causal_idx))
        B_true[causal_idx, k] = effects
        
    # Genetic Expression
    G_train = X_train @ B_true
    G_test = X_test @ B_true
    
    # 3. Non-Genetic Correlated Noise (U)
    V = np.random.uniform(-0.4, 0.4, (n_tx, n_tx))
    np.fill_diagonal(V, 1.0)
    V = V @ V.T
    V = V / np.max(V)
    
    U_train = np.random.multivariate_normal(np.zeros(n_tx), V, n_train) * np.sqrt(sigma_h)
    U_test = np.random.multivariate_normal(np.zeros(n_tx), V, n_test) * np.sqrt(sigma_h)
    
    # 4. Independent Noise (E)
    sigma_e2 = max(0.01, 1 - h2g - sigma_h)
    E_train = np.random.normal(0, np.sqrt(sigma_e2), (n_train, n_tx))
    E_test = np.random.normal(0, np.sqrt(sigma_e2), (n_test, n_tx))
    
    Y_train = G_train + U_train + E_train
    Y_test = G_test + U_test + E_test
    
    Y_train = (Y_train - Y_train.mean(axis=0)) / Y_train.std(axis=0, ddof=1)
    Y_test = (Y_test - Y_test.mean(axis=0)) / Y_test.std(axis=0, ddof=1)
    
    return X_train, Y_train, X_test, Y_test, B_true

def run_isotwas_r(X_df, Y_df, out_file):
    X_file = out_file + "_X.csv"
    Y_file = out_file + "_Y.csv"
    X_df.to_csv(X_file, index=False)
    Y_df.to_csv(Y_file, index=False)
    
    script_path = os.path.join(os.path.dirname(__file__), "tests", "run_isotwas_mrce.R")
    cmd = ["Rscript", script_path, X_file, Y_file, out_file]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if os.path.exists(X_file): os.remove(X_file)
    if os.path.exists(Y_file): os.remove(Y_file)
    
    if os.path.exists(out_file):
        B = pd.read_csv(out_file, index_col=0)
        os.remove(out_file)
        return B.values
    return np.zeros((X_df.shape[1], Y_df.shape[1]))

def compute_f1(B_true, B_est):
    true_active = (np.abs(B_true) > 1e-5)
    est_active = (np.abs(B_est) > 1e-5)
    tp = np.sum(true_active & est_active)
    fp = np.sum(~true_active & est_active)
    fn = np.sum(true_active & ~est_active)
    
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * (precision * recall) / (precision + recall)

def calc_r2(Y_true, Y_pred):
    r2_vals = []
    for k in range(Y_true.shape[1]):
        if np.var(Y_pred[:, k]) == 0:
            r2_vals.append(0.0)
        else:
            r2_vals.append(pearsonr(Y_true[:, k], Y_pred[:, k])[0]**2)
    return np.mean(r2_vals)

def run_scenario(name, params, n_iter=3):
    print(f"\n{'='*60}")
    print(f"Running Scenario: {name}")
    print(f"Params: {params}")
    print(f"{'='*60}")
    
    results = []
    
    # Parameters for grid search
    pg_uni = {'lambda_l1': [0.1, 0.05, 0.01], 'lambda_l2': [0.01]}
    pg_sg = {'lambda_g': [0.1, 0.05, 0.01], 'lambda_s': [0.05, 0.01, 0.005], 'lambda_r': [0.01]}
    pg_mrce = {'lambda_g': [0.1, 0.05, 0.01], 'lambda_omega': [0.1, 0.01]}

    for i in range(n_iter):
        print(f"  Iteration {i+1}/{n_iter}...", end=" ", flush=True)
        t_start = time.time()
        
        X_train, Y_train, X_test, Y_test, B_true = simulate_data(
            n_train=500, n_test=500, p=500, n_tx=3, seed=42+i, **params
        )
        
        n = X_train.shape[0]
        R = (X_train.T @ X_train) / (n - 1)
        C = (X_train.T @ Y_train) / (n - 1)
        S = (Y_train.T @ Y_train) / (n - 1)
        
        models = {
            'UniEN_EBIC': SummaryGridSearchCV(SummaryUnivariateElasticNet(), param_grid=pg_uni, mode='fixed'),
            'SG_Standard_EBIC': SummaryGridSearchCV(SMIPSparseGroup(), param_grid=pg_sg, mode='fixed', decoupled_stage2=False),
            'SG_Decoupled_EBIC': SummaryGridSearchCV(SMIPSparseGroup(), param_grid=pg_sg, mode='fixed', decoupled_stage2=True),
            'MRCE_EBIC': SummaryGridSearchCV(SMIPMRCE(), param_grid=pg_mrce, mode='fixed'),
            'MVSuSiE': SMIPMSuSiE(L=5, infinitesimal=False),
            'MVSuSiE_Inf': SMIPMSuSiE(L=5, infinitesimal=True)
        }
        
        iter_res = {'Scenario': name, 'Iteration': i+1}
        
        # 1. Individual-level isoTWAS (Baseline)
        out_b_file = f"/tmp/isotwas_sim_{name}_{i}.csv"
        B_iso = run_isotwas_r(pd.DataFrame(X_train), pd.DataFrame(Y_train), out_b_file)
        iter_res['isoTWAS_R2'] = calc_r2(Y_test, X_test @ B_iso)
        iter_res['isoTWAS_F1'] = compute_f1(B_true, B_iso)
        
        # 2. Summary-Level Models
        for m_name, model in models.items():
            try:
                model.fit(R, C, S=S, n=n)
                
                # Extract B
                if hasattr(model, 'best_estimator_'):
                    B_est = model.best_estimator_.B_
                else:
                    B_est = model.B_
                    
                iter_res[f'{m_name}_R2'] = calc_r2(Y_test, X_test @ B_est)
                iter_res[f'{m_name}_F1'] = compute_f1(B_true, B_est)
            except Exception as e:
                iter_res[f'{m_name}_R2'] = 0.0
                iter_res[f'{m_name}_F1'] = 0.0
                
        results.append(iter_res)
        print(f"Done in {time.time() - t_start:.1f}s")
        
    return results

if __name__ == "__main__":
    scenarios = {
        "1_Zero_Pleiotropy": {"p_s": 0.0, "p_c": 0.02, "sigma_h": 0.1, "h2g": 0.15},
        "2_High_Pleiotropy": {"p_s": 1.0, "p_c": 0.02, "sigma_h": 0.1, "h2g": 0.15},
        "3_Polygenic":       {"p_s": 0.5, "p_c": 0.10, "sigma_h": 0.1, "h2g": 0.25}
    }
    
    all_results = []
    for name, params in scenarios.items():
        res = run_scenario(name, params, n_iter=3)
        all_results.extend(res)
        
    df = pd.DataFrame(all_results)
    
    print("\n\n" + "#"*70)
    print("FINAL BENCHMARK RESULTS: SUMMARY EBIC MODELS vs ISOTWAS")
    print("#"*70)
    
    # Calculate means
    summary = df.groupby('Scenario').mean().drop(columns=['Iteration'])
    
    # Print R2 table
    r2_cols = [c for c in summary.columns if '_R2' in c]
    print("\n>>> Predictive R-squared (R2) <<<")
    print(summary[r2_cols].round(4).to_string())
    
    # Print F1 table
    f1_cols = [c for c in summary.columns if '_F1' in c]
    print("\n>>> Support Recovery (F1 Score) <<<")
    print(summary[f1_cols].round(4).to_string())
    
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_ebic_smip.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved detailed results to {out_path}")
