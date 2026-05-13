import os
import sys
import time
import subprocess
import numpy as np
import pandas as pd
import itertools

# Add smip path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from smip.models.smip_sg import SMIPSparseGroup
from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_mrce import SMIPMRCE
from smip.models.smip_susie import SMIPSuSiE
from smip.models.smip_msusie import SMIPMSuSiE
from smip.models.smip_susie_decoupled import SMIPSuSiEDecoupled
from smip.selection import SummaryGridSearchCV

def compute_f1(B_true, B_est):
    """Compute exact F1 score for support recovery."""
    true_support = np.abs(B_true) > 1e-8
    est_support = np.abs(B_est) > 1e-8
    
    tp = np.sum(true_support & est_support)
    fp = np.sum(~true_support & est_support)
    fn = np.sum(true_support & ~est_support)
    
    if tp == 0:
        return 0.0
    
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * (precision * recall) / (precision + recall)

def calc_r2_raw(Y_test, Y_pred):
    """Calculate strictly the Out-of-Sample Raw R2: 1 - SS_res / SS_tot"""
    ss_tot = np.sum((Y_test - np.mean(Y_test, axis=0))**2)
    ss_res = np.sum((Y_test - Y_pred)**2)
    
    if ss_tot == 0:
        return 0.0
    r2 = 1.0 - (ss_res / ss_tot)
    return r2

def run_smip_models(X_train, Y_train, X_test, Y_test, B_true):
    results = {}
    
    n, p = X_train.shape
    q = Y_train.shape[1]
    
    # Scale X and Y for SMIP
    X_mean = np.mean(X_train, axis=0)
    X_std = np.std(X_train, axis=0)
    X_std[X_std == 0] = 1.0
    X_train_scaled = (X_train - X_mean) / X_std
    
    Y_mean = np.mean(Y_train, axis=0)
    Y_std = np.std(Y_train, axis=0)
    Y_std[Y_std == 0] = 1.0
    Y_train_scaled = (Y_train - Y_mean) / Y_std
    
    # Precompute summary statistics
    R = (X_train_scaled.T @ X_train_scaled) / (n - 1)
    C = (X_train_scaled.T @ Y_train_scaled) / (n - 1)
    S = (Y_train_scaled.T @ Y_train_scaled) / (n - 1)
    
    # Very small grids for speed in testing
    pg_uni = {'lambda_l1': [0.05, 0.01], 'lambda_l2': [0.01]}
    pg_sg = {'lambda_g': [0.1, 0.05], 'lambda_s': [0.05, 0.01], 'lambda_r': [0.01]}
    pg_mrce = {'lambda_g': [0.1, 0.05], 'lambda_omega': [0.1]}
    
    models = {
        'UniEN': SummaryGridSearchCV(SummaryUnivariateElasticNet(), param_grid=pg_uni, gamma=0.5, df_method='element', decoupled_stage2=False),
        'UniSuSiE': SMIPSuSiE(n=n, L=5),
        'SG_Standard': SummaryGridSearchCV(SMIPSparseGroup(max_iter=2000), param_grid=pg_sg, gamma=0.5, df_method='row', decoupled_stage2=False),
        'SG_Decoupled': SummaryGridSearchCV(SMIPSparseGroup(max_iter=2000), param_grid=pg_sg, gamma=0.5, df_method='row', decoupled_stage2=True),
        'MRCE': SummaryGridSearchCV(SMIPMRCE(), param_grid=pg_mrce, gamma=0.5, df_method='element', decoupled_stage2=False),
        'MvSuSiE': SMIPMSuSiE(L=5, infinitesimal=False, verbose=True),
        'SuSiE_Decoupled': SMIPSuSiEDecoupled(n=n, L=5, pip_threshold=0.1, lambda_l2_grid=[0.1, 0.05, 0.01, 0.0])
    }
    
    for name, model in models.items():
        try:
            model.fit(R, C, S=S, n=n)
            
            # Extract B_est
            if hasattr(model, 'best_estimator_'):
                B_scaled = model.best_estimator_.B_
            else:
                B_scaled = model.B_
                
            # Unscale back to original Y scale and X scale
            B_unscaled = (B_scaled * Y_std) / X_std.reshape(-1, 1)
            
            Y_pred = X_test @ B_unscaled
            results[f'{name}_R2'] = calc_r2_raw(Y_test, Y_pred)
            results[f'{name}_F1'] = compute_f1(B_true, B_scaled)
        except Exception as e:
            print(f"  [Warning] Model {name} failed: {e}")
            results[f'{name}_R2'] = 0.0
            results[f'{name}_F1'] = 0.0

    return results

def run_isotwas(X_train, Y_train, X_test, Y_test, B_true):
    # Save training sets to files
    X_train_df = pd.DataFrame(X_train, index=[f"s{i}" for i in range(1, len(X_train)+1)], columns=[f"SNP{i}" for i in range(1, X_train.shape[1]+1)])
    Y_train_df = pd.DataFrame(Y_train, index=[f"s{i}" for i in range(1, len(Y_train)+1)], columns=[f"Isoform{i}" for i in range(1, Y_train.shape[1]+1)])
    
    X_train_df.to_csv("X_train_tmp.csv")
    Y_train_df.to_csv("Y_train_tmp.csv")
    
    cmd = ["Rscript", "run_compute_isotwas.R", "X_train_tmp.csv", "Y_train_tmp.csv", "B_est_isotwas_tmp.csv"]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    results = {}
    
    if os.path.exists("B_est_isotwas_tmp.csv"):
        B_est_df = pd.read_csv("B_est_isotwas_tmp.csv", index_col=0)
        B_est = B_est_df.values
        Y_pred = X_test @ B_est
        results['isoTWAS_R2'] = calc_r2_raw(Y_test, Y_pred)
        results['isoTWAS_F1'] = compute_f1(B_true, B_est)
    else:
        results['isoTWAS_R2'] = 0.0
        results['isoTWAS_F1'] = 0.0
        
    return results

def run_scenario(name, params, n_iter=1):
    print(f"\n{'='*70}")
    print(f"Running Scenario: {name}")
    print(f"Params: {params}")
    print(f"{'='*70}")
    
    n_train = 400
    n_test = 100
    p = 500
    n_tx = 3
    
    scenario_results = []
    
    for i in range(n_iter):
        t0 = time.time()
        print(f"  Iteration {i+1}/{n_iter}... ", end="", flush=True)
        
        # 1. Generate data
        cmd_gen = [
            "Rscript", "generate_isotwas_sim.R",
            str(n_train), str(n_test), str(p), str(n_tx),
            str(params['p_causal']), str(params['prop_shared']),
            str(params['eqtl_h2']), str(params['heterogeneity']), "."
        ]
        
        res_gen = subprocess.run(cmd_gen, capture_output=True, text=True)
        if res_gen.returncode != 0:
            print("Error generating data!")
            print(res_gen.stderr)
            continue
            
        X = pd.read_csv("sim_X.csv").values
        Y = pd.read_csv("sim_Y.csv").values
        B_true = pd.read_csv("sim_B.csv").values
        
        X_train, X_test = X[:n_train], X[n_train:]
        Y_train, Y_test = Y[:n_train], Y[n_train:]
        
        # 2. Run SMIP
        res_smip = run_smip_models(X_train, Y_train, X_test, Y_test, B_true)
        
        # 3. Run isoTWAS
        res_isotwas = run_isotwas(X_train, Y_train, X_test, Y_test, B_true)
        
        # Combine
        res = {**res_smip, **res_isotwas}
        res['Scenario'] = name
        res['Iteration'] = i + 1
        scenario_results.append(res)
        
        print(f"Done in {time.time() - t0:.1f}s")
        
    return scenario_results

if __name__ == "__main__":
    work_dir = "/Users/wangshixian/Documents/project/SMIP/gemini_code/benchmark"
    os.chdir(work_dir)
    
    scenarios = {
        "1_Zero_Pleiotropy": {"p_causal": 0.05, "prop_shared": 0.0, "eqtl_h2": 0.05, "heterogeneity": 0.1},
        "2_High_Pleiotropy": {"p_causal": 0.05, "prop_shared": 1.0, "eqtl_h2": 0.05, "heterogeneity": 0.1},
    }
    
    all_results = []
    
    for name, params in scenarios.items():
        res = run_scenario(name, params, n_iter=1)
        all_results.extend(res)
        
    df_results = pd.DataFrame(all_results)
    
    summary = df_results.groupby('Scenario').mean(numeric_only=True).drop(columns=['Iteration'])
    
    print("\n>>> Predictive Raw R-squared (R2) <<<")
    r2_cols = [c for c in summary.columns if '_R2' in c]
    print(summary[r2_cols].round(4).to_string())
    
    print("\n>>> Support Recovery (F1 Score) <<<")
    f1_cols = [c for c in summary.columns if '_F1' in c]
    print(summary[f1_cols].round(4).to_string())
    
    out_file = "benchmark_isotwas_sim_results.csv"
    df_results.to_csv(out_file, index=False)
    print(f"\nDetailed results saved to {out_file}")
