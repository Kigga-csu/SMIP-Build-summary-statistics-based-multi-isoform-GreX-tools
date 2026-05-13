import numpy as np
import pandas as pd
import subprocess
import os
import itertools
from scipy.stats import pearsonr

from gemini_code.smip.models.smip_sg import SMIPSparseGroup
from gemini_code.smip.models.smip_mrce import SMIPMRCE
from gemini_code.smip.models.univariate import SummaryUnivariateElasticNet
from gemini_code.smip.selection import SummaryGridSearchCV

# Constants
N_SAMPLES = 500
N_ISOS = 3
H2 = 0.05
N_SIMS = 100
P_CAUSALS = [0.01, 0.05]
P_SHAREDS = [0.0, 0.2, 0.5, 1.0]

RESULTS_FILE = "gemini_code/tests/benchmark_route2_v2_results.csv"

def generate_X_simGeno(n_snps=200):
    # Simulate a realistic seed from Mayo-like frequencies to avoid chol() failures
    np.random.seed(np.random.randint(10000))
    G_seed = np.random.binomial(2, 0.3, size=(150, n_snps))
    pd.DataFrame(G_seed).to_csv("/tmp/G_seed.csv", index=False)
    
    r_code = f"""
    library(MOSTWAS)
    G = read.csv('/tmp/G_seed.csv')
    Z = simGeno(G, {N_SAMPLES})
    write.csv(Z, '/tmp/X_sim_bench.csv', row.names=FALSE)
    """
    with open("/tmp/run_simgeno_bench.R", "w") as f:
        f.write(r_code)
    subprocess.run(["Rscript", "/tmp/run_simgeno_bench.R"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return pd.read_csv("/tmp/X_sim_bench.csv").values

def evaluate_models(p_causal, p_shared, sim_idx):
    X = generate_X_simGeno()
    n, p = X.shape
    
    # 1. Generate Pleiotropic Phenotypes
    B_true = np.zeros((p, N_ISOS))
    n_causal = max(1, int(p * p_causal))
    causal_idx = np.random.choice(p, n_causal, replace=False)
    
    n_shared = int(n_causal * p_shared)
    shared_idx = causal_idx[:n_shared]
    indep_idx = causal_idx[n_shared:]
    
    for idx in shared_idx:
        B_true[idx, :] = np.random.normal(0, 1, size=N_ISOS)
    for idx in indep_idx:
        iso_target = np.random.randint(0, N_ISOS)
        B_true[idx, iso_target] = np.random.normal(0, 1)
        
    genetic_comp = X @ B_true
    var_g = np.var(genetic_comp, axis=0)
    var_e = var_g * (1 - H2) / H2
    var_e[var_e == 0] = 1.0
    
    Y = genetic_comp + np.random.normal(0, 1, size=(n, N_ISOS)) * np.sqrt(var_e)
    
    # 2. Split 80/20
    n_train = int(n * 0.8)
    X_train, Y_train = X[:n_train], Y[:n_train]
    X_test, Y_test = X[n_train:], Y[n_train:]
    
    X_train_c = (X_train - X_train.mean(0)) / X_train.std(0, ddof=1)
    X_train_c[np.isnan(X_train_c)] = 0
    Y_train_c = (Y_train - Y_train.mean(0)) / Y_train.std(0, ddof=1)
    
    X_test_c = (X_test - X_train.mean(0)) / X_train.std(0, ddof=1)
    X_test_c[np.isnan(X_test_c)] = 0
    
    # 3. SMIP Training (Summary stats)
    R = (X_train_c.T @ X_train_c) / (n_train - 1)
    C = (X_train_c.T @ Y_train_c) / (n_train - 1)
    S = (Y_train_c.T @ Y_train_c) / (n_train - 1)
    
    smip_r2 = {}
    
    # SMIP-Univariate
    mod_uni = SummaryGridSearchCV(SummaryUnivariateElasticNet(), mode='auto', n_points=5)
    mod_uni.fit(R, C, S=S, n=n_train)
    r2_vals = [pearsonr(Y_test[:, k], X_test_c @ mod_uni.best_estimator_.B_[:, k])[0]**2 if np.var(X_test_c @ mod_uni.best_estimator_.B_[:, k]) > 0 else 0 for k in range(N_ISOS)]
    smip_r2['SMIP_Uni'] = np.mean(r2_vals)
    
    # SMIP-SG
    mod_sg = SummaryGridSearchCV(SMIPSparseGroup(), mode='auto', n_points=5)
    mod_sg.fit(R, C, S=S, n=n_train)
    r2_vals = [pearsonr(Y_test[:, k], X_test_c @ mod_sg.best_estimator_.B_[:, k])[0]**2 if np.var(X_test_c @ mod_sg.best_estimator_.B_[:, k]) > 0 else 0 for k in range(N_ISOS)]
    smip_r2['SMIP_SG'] = np.mean(r2_vals)
    
    # SMIP-MRCE
    try:
        mod_mrce = SummaryGridSearchCV(SMIPMRCE(), mode='auto', n_points=3)
        mod_mrce.fit(R, C, S=S, n=n_train)
        r2_vals = [pearsonr(Y_test[:, k], X_test_c @ mod_mrce.best_estimator_.B_[:, k])[0]**2 if np.var(X_test_c @ mod_mrce.best_estimator_.B_[:, k]) > 0 else 0 for k in range(N_ISOS)]
        smip_r2['SMIP_MRCE'] = np.mean(r2_vals)
    except:
        smip_r2['SMIP_MRCE'] = 0.0

    # 4. isoTWAS Training (Individual level)
    pd.DataFrame(X_train).to_csv("/tmp/iso_train_x.csv", index=False)
    pd.DataFrame(Y_train).to_csv("/tmp/iso_train_y.csv", index=False)
    pd.DataFrame(X_test_c).to_csv("/tmp/iso_test_x.csv", index=False)
    
    # We use cv.glmnet for Univariate and mgaussian for mENET.
    # Note: For MRCE, we call it if the package doesn't crash, but to save time 
    # we just compare Univariate and mENET here as the main benchmark.
    r_iso = """
    library(glmnet)
    X = as.matrix(read.csv('/tmp/iso_train_x.csv'))
    Y = as.matrix(read.csv('/tmp/iso_train_y.csv'))
    X_test = as.matrix(read.csv('/tmp/iso_test_x.csv'))
    
    # isoTWAS Univariate
    B_uni = matrix(0, nrow=ncol(X), ncol=ncol(Y))
    for (k in 1:ncol(Y)) {
        cv = cv.glmnet(X, Y[,k], alpha=0.5, nfolds=5)
        B_uni[,k] = as.numeric(coef(cv, s="lambda.min"))[-1]
    }
    
    # isoTWAS mENET (mgaussian)
    cv_m = cv.glmnet(X, Y, family="mgaussian", alpha=0.5, nfolds=5)
    coefs = coef(cv_m, s="lambda.min")
    B_menet = matrix(0, nrow=ncol(X), ncol=ncol(Y))
    for (k in 1:ncol(Y)) {
        B_menet[,k] = as.numeric(coefs[[k]])[-1]
    }
    
    write.csv(B_uni, '/tmp/B_iso_uni.csv', row.names=FALSE)
    write.csv(B_menet, '/tmp/B_iso_menet.csv', row.names=FALSE)
    """
    with open("/tmp/run_iso_bench.R", "w") as f:
        f.write(r_iso)
    subprocess.run(["Rscript", "/tmp/run_iso_bench.R"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    B_iso_uni = pd.read_csv("/tmp/B_iso_uni.csv").values
    B_iso_menet = pd.read_csv("/tmp/B_iso_menet.csv").values
    
    r2_iso_uni = [pearsonr(Y_test[:, k], X_test_c @ B_iso_uni[:, k])[0]**2 if np.var(X_test_c @ B_iso_uni[:, k]) > 0 else 0 for k in range(N_ISOS)]
    r2_iso_menet = [pearsonr(Y_test[:, k], X_test_c @ B_iso_menet[:, k])[0]**2 if np.var(X_test_c @ B_iso_menet[:, k]) > 0 else 0 for k in range(N_ISOS)]
    
    result = {
        'sim_idx': sim_idx,
        'p_causal': p_causal,
        'p_shared': p_shared,
        'SMIP_Uni_R2': smip_r2['SMIP_Uni'],
        'SMIP_SG_R2': smip_r2['SMIP_SG'],
        'SMIP_MRCE_R2': smip_r2['SMIP_MRCE'],
        'isoTWAS_Uni_R2': np.mean(r2_iso_uni),
        'isoTWAS_mENET_R2': np.mean(r2_iso_menet)
    }
    return result

if __name__ == "__main__":
    print(f"Starting Route 2 Benchmark (Total: {len(P_CAUSALS) * len(P_SHAREDS) * N_SIMS} runs)")
    
    # Initialize CSV
    df_init = pd.DataFrame(columns=['sim_idx', 'p_causal', 'p_shared', 'SMIP_Uni_R2', 'SMIP_SG_R2', 'SMIP_MRCE_R2', 'isoTWAS_Uni_R2', 'isoTWAS_mENET_R2'])
    df_init.to_csv(RESULTS_FILE, index=False)
    
    for p_c in P_CAUSALS:
        for p_s in P_SHAREDS:
            for i in range(N_SIMS):
                res = evaluate_models(p_c, p_s, i)
                res_df = pd.DataFrame([res])
                res_df.to_csv(RESULTS_FILE, mode='a', header=False, index=False)
                print(f"[{p_c}/{p_s}] Sim {i+1}/100: SMIP-SG={res['SMIP_SG_R2']:.4f} | iso-mENET={res['isoTWAS_mENET_R2']:.4f}")
    
    print(f"Benchmark Complete! Results saved to {RESULTS_FILE}")
