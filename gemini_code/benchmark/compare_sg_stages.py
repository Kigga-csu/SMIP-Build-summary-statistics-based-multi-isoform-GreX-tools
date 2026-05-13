import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from smip.models.smip_sg import SMIPSparseGroup
from smip.selection import SummaryGridSearchCV
from benchmark_smip_vs_isotwas import simulate_data, compute_f1, compute_frobenius, compute_nonzero

import subprocess

def run_isotwas_mgaussian(X_train, Y_train):
    import uuid
    uid = uuid.uuid4().hex[:8]
    X_file = f"/tmp/X_{uid}.csv"
    Y_file = f"/tmp/Y_{uid}.csv"
    out_file = f"/tmp/B_{uid}.csv"
    
    pd.DataFrame(X_train).to_csv(X_file, index=False)
    pd.DataFrame(Y_train).to_csv(Y_file, index=False)
    
    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "tests/run_isotwas_mgaussian.R"))
    if not os.path.exists(script_path):
        script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tests/run_isotwas_mgaussian.R"))
        
    cmd = ["Rscript", script_path, X_file, Y_file, out_file]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    B_est = np.zeros((X_train.shape[1], Y_train.shape[1]))
    if os.path.exists(out_file):
        B_df = pd.read_csv(out_file, index_col=0)
        B_est = B_df.values
        os.remove(out_file)
    if os.path.exists(X_file): os.remove(X_file)
    if os.path.exists(Y_file): os.remove(Y_file)
    
    return B_est

def calc_r2_raw(Y_true, Y_pred):
    ss_tot = np.sum((Y_true - np.mean(Y_true, axis=0))**2)
    ss_res = np.sum((Y_true - Y_pred)**2)
    r2_raw = 1.0 - ss_res / ss_tot
    return r2_raw

def main():
    print("Simulating Data (N_train=1000, N_test=1000, p=500)...")
    X_train, Y_train, X_test, Y_test, B_true = simulate_data(
        n_train=1000, n_test=1000, p=500, n_tx=3, 
        p_c=0.02, p_s=0.0, h2g=0.15, seed=42
    )
    
    n = X_train.shape[0]
    R = (X_train.T @ X_train) / (n - 1)
    C = (X_train.T @ Y_train) / (n - 1)
    S = (Y_train.T @ Y_train) / (n - 1)
    
    param_grid = {
        'lambda_g': [0.1, 0.05, 0.01, 0.005],
        'lambda_s': [0.1, 0.05, 0.01, 0.005, 0.0]
    }
    
    results = []
    
    # 1. Standard SG (One-stage)
    print("\nRunning Standard SG (One-stage Grid Search)...")
    t0 = time.time()
    sg_std = SummaryGridSearchCV(
        estimator=SMIPSparseGroup(),
        param_grid=param_grid,
        df_method='element',
        gamma=0.5,
        decoupled_stage2=False
    )
    sg_std.fit(R, C, S, n=n)
    B_std = sg_std.best_estimator_.B_
    t_std = time.time() - t0
    
    Y_pred_std = X_test @ B_std
    results.append({
        'Model': 'Standard SG (Stage 1)',
        'Runtime (s)': t_std,
        'Best params': str(sg_std.best_params_),
        'Raw R2': calc_r2_raw(Y_test, Y_pred_std),
        'F1 Score': compute_f1(B_true, B_std),
        'Frobenius': compute_frobenius(B_true, B_std),
        'df (NonZero)': compute_nonzero(B_std)
    })
    
    # 2. Decoupled SG (Two-stage)
    print("Running Decoupled SG (Two-stage)...")
    t0 = time.time()
    sg_dec = SummaryGridSearchCV(
        estimator=SMIPSparseGroup(),
        param_grid=param_grid,
        df_method='element',
        gamma=0.5,
        decoupled_stage2=True
    )
    sg_dec.fit(R, C, S, n=n)
    B_dec = sg_dec.best_estimator_.B_
    t_dec = time.time() - t0
    
    Y_pred_dec = X_test @ B_dec
    results.append({
        'Model': 'Decoupled SG (Stage 1 + 2)',
        'Runtime (s)': t_dec,
        'Best params': str(sg_dec.best_params_),
        'Raw R2': calc_r2_raw(Y_test, Y_pred_dec),
        'F1 Score': compute_f1(B_true, B_dec),
        'Frobenius': compute_frobenius(B_true, B_dec),
        'df (NonZero)': compute_nonzero(B_dec)
    })
    
    # 3. isoTWAS (mgaussian)
    print("Running isoTWAS (M-Gaussian with Individual Data CV)...")
    t0 = time.time()
    B_iso = run_isotwas_mgaussian(X_train, Y_train)
    t_iso = time.time() - t0
    
    Y_pred_iso = X_test @ B_iso
    results.append({
        'Model': 'isoTWAS (Individual mgaussian)',
        'Runtime (s)': t_iso,
        'Best params': 'CV 5-fold (alpha=0,0.5,1)',
        'Raw R2': calc_r2_raw(Y_test, Y_pred_iso),
        'F1 Score': compute_f1(B_true, B_iso),
        'Frobenius': compute_frobenius(B_true, B_iso),
        'df (NonZero)': compute_nonzero(B_iso)
    })
    
    df_res = pd.DataFrame(results)
    print("\n" + "="*80)
    print("COMPARISON: STANDARD SG vs DECOUPLED SG (N=1000)")
    print("="*80)
    print(df_res.to_string(index=False, float_format='%.6f'))

if __name__ == "__main__":
    main()
