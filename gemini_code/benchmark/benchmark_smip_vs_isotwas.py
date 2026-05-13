import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import time
import subprocess

# Add SMIP root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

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
                  p_c=0.01, p_s=0.5, h2g=0.1, sigma_h=0.1, seed=None, X_real=None):
    if seed is not None:
        np.random.seed(seed)
        
    # 1. Genotypes (X)
    if X_real is not None:
        # Use real genotypes (e.g. Mayo AD data)
        n_total_avail, p_real = X_real.shape
        # We use the available p SNPs (overriding the p argument if they differ)
        p = p_real
        
        # Randomly sample train and test indices from the real data
        idx = np.random.choice(n_total_avail, n_train + n_test, replace=False)
        X_train = X_real[idx[:n_train], :]
        X_test = X_real[idx[n_train:], :]
    else:
        # Fallback: AR(1) LD
        Sigma_LD = generate_ar1_ld(p, rho=0.5)
        X_train = np.random.multivariate_normal(np.zeros(p), Sigma_LD, n_train)
        X_test = np.random.multivariate_normal(np.zeros(p), Sigma_LD, n_test)
    
    # Standardize X (matches the apply((x-mean(x))/sd(x)) logic in R)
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
    
    script_path = os.path.join(os.path.dirname(__file__), "../tests/run_isotwas_mgaussian.R")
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

def compute_frobenius(B_true, B_est):
    norm_true = np.linalg.norm(B_true, 'fro')
    if norm_true < 1e-12:
        return 0.0
    return np.linalg.norm(B_est - B_true, 'fro') / norm_true

def compute_nonzero(B_est):
    # Number of SNPs with any non-zero effect across isoforms
    return np.sum(np.any(np.abs(B_est) > 1e-8, axis=1))

def calc_r2(Y_true, Y_pred):
    r2_vals = []
    for k in range(Y_true.shape[1]):
        y_t = Y_true[:, k]
        y_p = Y_pred[:, k]
        ss_tot = np.sum((y_t - np.mean(y_t))**2)
        ss_res = np.sum((y_t - y_p)**2)
        if ss_tot == 0:
            r2_vals.append(0.0)
        else:
            r2_vals.append(1.0 - ss_res / ss_tot)
    return np.mean(r2_vals)

def calc_adj_r2(Y_true, Y_pred, B_est):
    n = Y_true.shape[0]
    r2_vals = []
    for k in range(Y_true.shape[1]):
        if np.var(Y_pred[:, k]) == 0:
            r2_vals.append(0.0)
        else:
            r2 = pearsonr(Y_true[:, k], Y_pred[:, k])[0]**2
            df_k = np.sum(np.abs(B_est[:, k]) > 1e-8)
            denom = max(n - df_k - 1, 1)
            adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / denom
            r2_vals.append(max(0.0, adj_r2))
    return np.mean(r2_vals)

def run_scenario(name, params, X_real=None, n_iter=3):
    print(f"\n{'='*70}")
    print(f"Running Scenario: {name}")
    print(f"Params: {params}")
    print(f"{'='*70}")
    
    results = []
    
    # Parameters for grid search
    pg_uni = {'lambda_l1': [0.1, 0.05, 0.01], 'lambda_l2': [0.01]}
    pg_sg = {'lambda_g': [0.1, 0.05, 0.01], 'lambda_s': [0.05, 0.01, 0.005], 'lambda_r': [0.01]}
    pg_mrce = {'lambda_g': [0.1, 0.05, 0.01], 'lambda_omega': [0.1, 0.01]}

    for i in range(n_iter):
        print(f"  Iteration {i+1}/{n_iter}...", end=" ", flush=True)
        t_start = time.time()
        
        X_train, Y_train, X_test, Y_test, B_true = simulate_data(
            n_train=180, n_test=69, p=500, n_tx=3, seed=42+i, X_real=X_real, **params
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
        t_iso_start = time.time()
        out_b_file = f"/tmp/isotwas_sim_{name}_{i}.csv"
        B_iso = run_isotwas_r(pd.DataFrame(X_train), pd.DataFrame(Y_train), out_b_file)
        iter_res['isoTWAS_R2'] = calc_r2(Y_test, X_test @ B_iso)
        iter_res['isoTWAS_Adj_R2'] = calc_adj_r2(Y_test, X_test @ B_iso, B_iso)
        iter_res['isoTWAS_F1'] = compute_f1(B_true, B_iso)
        iter_res['isoTWAS_Frob'] = compute_frobenius(B_true, B_iso)
        iter_res['isoTWAS_NonZero'] = compute_nonzero(B_iso)
        iter_res['isoTWAS_Time'] = time.time() - t_iso_start
        
        # 2. Summary-Level Models
        for m_name, model in models.items():
            t_m_start = time.time()
            try:
                model.fit(R, C, S=S, n=n)
                
                # Extract B
                if hasattr(model, 'best_estimator_'):
                    B_est = model.best_estimator_.B_
                else:
                    B_est = model.B_
                    
                Y_pred = X_test @ B_est
                iter_res[f'{m_name}_R2'] = calc_r2(Y_test, Y_pred)
                iter_res[f'{m_name}_Adj_R2'] = calc_adj_r2(Y_test, Y_pred, B_est)
                iter_res[f'{m_name}_F1'] = compute_f1(B_true, B_est)
                iter_res[f'{m_name}_Frob'] = compute_frobenius(B_true, B_est)
                iter_res[f'{m_name}_NonZero'] = compute_nonzero(B_est)
                iter_res[f'{m_name}_Time'] = time.time() - t_m_start
            except Exception as e:
                iter_res[f'{m_name}_R2'] = 0.0
                iter_res[f'{m_name}_Adj_R2'] = 0.0
                iter_res[f'{m_name}_F1'] = 0.0
                iter_res[f'{m_name}_Frob'] = 1.0
                iter_res[f'{m_name}_NonZero'] = 0
                iter_res[f'{m_name}_Time'] = time.time() - t_m_start
                
        results.append(iter_res)
        print(f"Done in {time.time() - t_start:.1f}s")
        
    return results

if __name__ == "__main__":
    scenarios = {
        "1_Zero_Pleiotropy": {"p_s": 0.0, "p_c": 0.02, "sigma_h": 0.1, "h2g": 0.05},
        "2_High_Pleiotropy": {"p_s": 1.0, "p_c": 0.02, "sigma_h": 0.1, "h2g": 0.05},
        "3_Polygenic":       {"p_s": 0.5, "p_c": 0.02, "sigma_h": 0.1, "h2g": 0.05}
    }
    
    # -------------------------------------------------------------
    # Load real Mayo AD data (using first 500 SNPs for the cis-window)
    # -------------------------------------------------------------
    print("Loading real Mayo AD genotype data...")
    mayo_path = "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt"
    # Read only first 500 SNPs (rows) to form our p=500 cis-window
    df_mayo = pd.read_csv(mayo_path, sep="\t", nrows=500, index_col=0)
    
    # Transpose so rows=Samples, cols=SNPs
    mayo_X = df_mayo.T.values
    
    # Handle NA values (Impute with column median)
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    mayo_X = imputer.fit_transform(mayo_X)
    print(f"Loaded Mayo X shape: {mayo_X.shape}")
    
    all_results = []
    for name, params in scenarios.items():
        # NOTE: Pass X_real=mayo_X here!
        res = run_scenario(name, params, X_real=mayo_X, n_iter=2)
        all_results.extend(res)
        
    df = pd.DataFrame(all_results)
    
    print("\n\n" + "#"*70)
    print("FINAL BENCHMARK RESULTS: EBIC-TUNED SUMMARY MODELS vs ISOTWAS")
    print("#"*70)
    
    # Calculate means
    summary = df.groupby('Scenario').mean().drop(columns=['Iteration'])
    
    # Print R2 table
    print("\n>>> Predictive R-squared (R2) <<<")
    r2_cols = [c for c in summary.columns if '_R2' in c and 'Adj' not in c]
    print(summary[r2_cols].round(4).to_string())
    
    # Print Adj R2 table
    print("\n>>> Adjusted R-squared (Adj-R2) <<<")
    adj_r2_cols = [c for c in summary.columns if '_Adj_R2' in c]
    print(summary[adj_r2_cols].round(4).to_string())
    
    # Print F1 table
    print("\n>>> Support Recovery (F1 Score) <<<")
    f1_cols = [c for c in summary.columns if '_F1' in c]
    print(summary[f1_cols].round(4).to_string())
    
    # Print Frobenius Norm table
    print("\n>>> Estimation Error (Frobenius Norm) <<<")
    frob_cols = [c for c in summary.columns if '_Frob' in c]
    print(summary[frob_cols].round(4).to_string())
    
    # Print Non-Zero SNPs table
    print("\n>>> Sparsity (Non-Zero SNPs) <<<")
    nz_cols = [c for c in summary.columns if '_NonZero' in c]
    print(summary[nz_cols].round(1).to_string())
    
    # Print Time table
    print("\n>>> Runtime (Seconds) <<<")
    time_cols = [c for c in summary.columns if '_Time' in c]
    print(summary[time_cols].round(2).to_string())
    
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_ebic_smip.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved detailed results to {out_path}")
