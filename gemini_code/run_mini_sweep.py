import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import subprocess
from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup
from smip.models.smip_mrce import SMIPMRCE
from smip.selection import SummaryGridSearchCV

def generate_ar1_ld(p, rho=0.5):
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx)

def simulate_data(n_train=300, n_test=300, p=300, n_tx=3, p_c=0.01, p_s=0.5, h2g=0.1, sigma_h=0.1, seed=42):
    np.random.seed(seed)
    Sigma_LD = generate_ar1_ld(p, rho=0.5)
    X_train = np.random.multivariate_normal(np.zeros(p), Sigma_LD, n_train)
    X_test = np.random.multivariate_normal(np.zeros(p), Sigma_LD, n_test)
    X_train = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0, ddof=1)
    X_test = (X_test - X_test.mean(axis=0)) / X_test.std(axis=0, ddof=1)
    
    B_true = np.zeros((p, n_tx))
    n_q = max(1, int(p_c * p))
    n_shared = int(p_s * n_q)
    
    shared_idx = np.random.choice(p, n_shared, replace=False) if n_shared > 0 else np.array([], dtype=int)
    remaining_idx = np.setdiff1d(np.arange(p), shared_idx)
    
    for k in range(n_tx):
        n_specific = n_q - n_shared
        specific_idx = np.random.choice(remaining_idx, n_specific, replace=False) if n_specific > 0 else np.array([], dtype=int)
        causal_idx = np.concatenate([shared_idx, specific_idx]).astype(int)
        B_true[causal_idx, k] = np.random.normal(0, np.sqrt(h2g / n_q), len(causal_idx))
        
    V = np.random.uniform(-0.4, 0.4, (n_tx, n_tx))
    np.fill_diagonal(V, 1.0)
    V = V @ V.T
    V = V / np.max(V)
    
    U_train = np.random.multivariate_normal(np.zeros(n_tx), V, n_train) * np.sqrt(sigma_h)
    U_test = np.random.multivariate_normal(np.zeros(n_tx), V, n_test) * np.sqrt(sigma_h)
    
    sigma_e2 = max(0.01, 1 - h2g - sigma_h)
    E_train = np.random.normal(0, np.sqrt(sigma_e2), (n_train, n_tx))
    E_test = np.random.normal(0, np.sqrt(sigma_e2), (n_test, n_tx))
    
    Y_train = X_train @ B_true + U_train + E_train
    Y_test = X_test @ B_true + U_test + E_test
    
    Y_train = (Y_train - Y_train.mean(axis=0)) / Y_train.std(axis=0, ddof=1)
    Y_test = (Y_test - Y_test.mean(axis=0)) / Y_test.std(axis=0, ddof=1)
    
    return X_train, Y_train, X_test, Y_test, B_true

def compute_f1(B_true, B_est):
    true_active = (np.abs(B_true) > 1e-5)
    est_active = (np.abs(B_est) > 1e-5)
    tp = np.sum(true_active & est_active)
    fp = np.sum(~true_active & est_active)
    fn = np.sum(true_active & ~est_active)
    if tp == 0: return 0.0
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

def compute_reconstruction(B_gold, B_est):
    v_gold = B_gold.flatten()
    v_est = B_est.flatten()
    if np.var(v_gold) == 0 or np.var(v_est) == 0: return 0.0
    return pearsonr(v_gold, v_est)[0]

def run():
    print("Simulating test scenario (Pleiotropy: p_s=1.0, sigma_h=0.1, h2g=0.5, N=500)...")
    X_train, Y_train, X_test, Y_test, B_true = simulate_data(n_train=500, p_s=1.0, sigma_h=0.1, h2g=0.5, seed=123)
    
    p = X_train.shape[1]
    n_tx = Y_train.shape[1]
    
    X_df = pd.DataFrame(X_train, columns=[f"SNP_{j}" for j in range(p)], index=[f"S_{i}" for i in range(X_train.shape[0])])
    Y_df = pd.DataFrame(Y_train, columns=[f"TX_{j}" for j in range(n_tx)], index=[f"S_{i}" for i in range(X_train.shape[0])])
    
    X_file = "/tmp/mini_X.csv"
    Y_file = "/tmp/mini_Y.csv"
    out_file = "/tmp/mini_out"
    X_df.to_csv(X_file, index=False)
    Y_df.to_csv(Y_file, index=False)
    
    print("Running isoTWAS Individual-level Models in R...")
    script_path = os.path.join(os.path.dirname(__file__), "tests", "run_all_isotwas.R")
    cmd = ["Rscript", script_path, X_file, Y_file, out_file]
    subprocess.run(cmd)
    
    iso_B = {}
    for m in ["mrce", "sgl", "uni"]:
        f = f"{out_file}_{m}.csv"
        if os.path.exists(f):
            iso_B[m] = pd.read_csv(f, index_col=0).values
        else:
            iso_B[m] = np.zeros((p, n_tx))
            
    print("\\nRunning SMIP Summary-level Models in Python...")
    n = X_train.shape[0]
    R = (X_train.T @ X_train) / (n - 1)
    C = (X_train.T @ Y_train) / (n - 1)
    S = (Y_train.T @ Y_train) / (n - 1)
    
    models = {
        'uni': SummaryGridSearchCV(SummaryUnivariateElasticNet(), mode='auto', n_points=10),
        'sgl': SummaryGridSearchCV(SMIPSparseGroup(), mode='auto', n_points=10),
        'mrce': SummaryGridSearchCV(SMIPMRCE(), mode='auto', n_points=10)
    }
    
    smip_B = {}
    for name, model in models.items():
        try:
            model.fit(R, C, S=S, n=n)
            smip_B[name] = model.best_estimator_.B_
        except:
            smip_B[name] = np.zeros((p, n_tx))
            
    print("\\n" + "="*60)
    print("RECONSTRUCTION FIDELITY & PERFORMANCE (isoTWAS vs SMIP)")
    print("="*60)
    
    for m in ["uni", "sgl", "mrce"]:
        print(f"\\nMODEL: {m.upper()}")
        b_iso = iso_B[m]
        b_smip = smip_B[m]
        
        iso_r2 = calc_r2(Y_test, X_test @ b_iso)
        smip_r2 = calc_r2(Y_test, X_test @ b_smip)
        
        iso_f1 = compute_f1(B_true, b_iso)
        smip_f1 = compute_f1(B_true, b_smip)
        
        recon = compute_reconstruction(b_iso, b_smip)
        
        print(f"  isoTWAS (Individual) -> R2: {iso_r2:.4f} | F1: {iso_f1:.4f}")
        print(f"  SMIP    (Summary)    -> R2: {smip_r2:.4f} | F1: {smip_f1:.4f}")
        print(f"  --> Reconstruction Correlation: {recon:.4f}")

if __name__ == "__main__":
    run()
