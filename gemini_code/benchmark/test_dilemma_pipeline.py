import os
import subprocess
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
import sys

# Add smip to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from smip.models.smip_msusie import SMIPMSuSiE

def run_dilemma_test():
    print("1. Generating simulated data using generate_isotwas_sim.R...")
    # Parameters for high heritability to ensure signal
    n_train, n_test, p, n_tx = 5000, 500, 200, 3
    p_causal, prop_shared, eqtl_h2, heterogeneity = 0.1, 0.5, 0.1, 0.1
    
    cmd_gen = [
        "Rscript", "generate_isotwas_sim.R",
        str(n_train), str(n_test), str(p), str(n_tx),
        str(p_causal), str(prop_shared),
        str(eqtl_h2), str(heterogeneity), "."
    ]
    res_gen = subprocess.run(cmd_gen, capture_output=True, text=True)
    if res_gen.returncode != 0:
        raise RuntimeError(f"Data generation failed:\n{res_gen.stderr}")

    print("2. Loading Individual-level Data...")
    X = pd.read_csv("sim_X.csv").values
    Y = pd.read_csv("sim_Y.csv").values
    B_true = pd.read_csv("sim_B.csv").values
    
    X_train, X_test = X[:n_train], X[n_train:]
    Y_train, Y_test = Y[:n_train], Y[n_train:]

    # Strictly replicate R's scale() function (ddof=1)
    X_train_mean, X_train_std = X_train.mean(axis=0), X_train.std(axis=0, ddof=1)
    Y_train_mean, Y_train_std = Y_train.mean(axis=0), Y_train.std(axis=0, ddof=1)
    
    X_train = (X_train - X_train_mean) / (X_train_std + 1e-12)
    Y_train = (Y_train - Y_train_mean) / (Y_train_std + 1e-12)
    
    X_test  = (X_test - X_train_mean) / (X_train_std + 1e-12)
    Y_test  = (Y_test - Y_train_mean) / (Y_train_std + 1e-12)
    
    print("3. Computing Summary Statistics...")
    R_train = np.corrcoef(X_train, rowvar=False)
    p_act = X_train.shape[1]
    K = Y_train.shape[1]
    
    C = np.zeros((p_act, K))
    for k in range(K):
        for j in range(p_act):
            C[j, k] = np.corrcoef(X_train[:, j], Y_train[:, k])[0, 1]

    # Evaluate Theoretical Ceiling (True B)
    r2_true = []
    for k in range(K):
        # Predict on raw scale and evaluate against raw scale Y to find theoretical max
        pred_true = X[n_train:] @ B_true[:, k]
        r2_t = r2_score(Y[n_train:, k], pred_true)
        r2_true.append(r2_t)
    print(f"   [Theoretical Ceiling] True B R2: {np.mean(r2_true):.4f}")

    print("4. Running Stage 1: MV-SuSiE (Support Recovery)...")
    # L=10 matching the debug script where MvSuSiE ran very successfully
    msusie = SMIPMSuSiE(L=10, infinitesimal=False, verbose=False)
    msusie.fit(R_train, C, n=n_train)
    
    try:
        pip = msusie.get_pip()
    except Exception as e:
        print("Failed to get PIP:", e)
        pip = np.zeros(p_act)
    
    # Select Active Set based on PIP > 0.05
    active_idx = np.where(pip > 0.05)[0]
    if len(active_idx) < 2:
        print("   MvSuSiE signals were extremely weak (all PIP < 0.05). Forcing top 5 SNPs to demonstrate reconstruction dilemma.")
        active_idx = np.argsort(pip)[-5:]
    else:
        print(f"   Active Set Size (PIP > 0.05): {len(active_idx)} SNPs")
        
    R_act = R_train[np.ix_(active_idx, active_idx)]
    
    r2_A_list, r2_B_list, r2_C_list = [], [], []
    norm_A_list, norm_B_list, norm_C_list = [], [], []
    
    print("5. Evaluating Stage 2 Weight Reconstruction...")
    for k in range(K):
        C_act = C[active_idx, k]
        
        # Strategy A: Raw MV-SuSiE Posterior Mean
        PM = msusie.B_[active_idx, k]
        pred_A = X_test[:, active_idx] @ PM
        r2_A_list.append(r2_score(Y_test[:, k], pred_A))
        norm_A_list.append(np.linalg.norm(PM))
        
        # Strategy B: Naive Fixed Ridge (lambda = 1e-4)
        B_naive = np.linalg.solve(R_act + 1e-4 * np.eye(len(active_idx)), C_act)
        pred_B = X_test[:, active_idx] @ B_naive
        r2_B_list.append(r2_score(Y_test[:, k], pred_B))
        norm_B_list.append(np.linalg.norm(B_naive))
        
        # Strategy C: GCV Tuned Ridge
        lambdas = np.logspace(-4, 3, 100)
        best_gcv, best_B = np.inf, None
        
        d = np.linalg.eigvalsh(R_act)
        for lam in lambdas:
            B_lam = np.linalg.solve(R_act + lam * np.eye(len(active_idx)), C_act)
            rss = 1 - 2 * np.dot(C_act, B_lam) + np.dot(B_lam, R_act @ B_lam)
            tr_H = np.sum(d / (d + lam))
            gcv = rss / ((1 - tr_H / n_train)**2)
            if gcv < best_gcv:
                best_gcv, best_B = gcv, B_lam
                
        pred_C = X_test[:, active_idx] @ best_B
        r2_C_list.append(r2_score(Y_test[:, k], pred_C))
        norm_C_list.append(np.linalg.norm(best_B))

    print("\n=================================================================")
    print("Test Set R^2 (Averaged across Isoforms)")
    print(f"Strategy A (Raw MvSuSiE PM)     : R2 = {np.mean(r2_A_list):7.4f} | ||B||_2 = {np.mean(norm_A_list):7.4f}")
    print(f"Strategy B (Naive Ridge 1e-4)   : R2 = {np.mean(r2_B_list):7.4f} | ||B||_2 = {np.mean(norm_B_list):7.4f}")
    print(f"Strategy C (GCV Tuned Ridge)    : R2 = {np.mean(r2_C_list):7.4f} | ||B||_2 = {np.mean(norm_C_list):7.4f}")
    print("=================================================================\n")

if __name__ == "__main__":
    run_dilemma_test()
