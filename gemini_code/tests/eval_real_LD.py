import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import sys
from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup
from smip.models.smip_mrce import SMIPMRCE
from smip.selection import SummaryGridSearchCV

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

print("\n--- Python SMIP vs isoTWAS Direct Evaluation ---")
X = pd.read_csv("/tmp/real_LD_X.csv").values
Y = pd.read_csv("/tmp/real_LD_Y.csv").values
B_true = pd.read_csv("/tmp/real_LD_B.csv").values

# Summary stats
n = X.shape[0]
X_c = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
X_c[np.isnan(X_c)] = 0
Y_c = (Y - Y.mean(axis=0)) / Y.std(axis=0, ddof=1)

R = (X_c.T @ X_c) / (n - 1)
C = (X_c.T @ Y_c) / (n - 1)
S = (Y_c.T @ Y_c) / (n - 1)

models = {
    'uni': SummaryGridSearchCV(SummaryUnivariateElasticNet(), mode='auto', n_points=10),
    'sgl': SummaryGridSearchCV(SMIPSparseGroup(), mode='auto', n_points=10),
    'mrce': SummaryGridSearchCV(SMIPMRCE(), mode='auto', n_points=10)
}

smip_B = {}
print("Fitting SMIP models...")
for name, model in models.items():
    try:
        model.fit(R, C, S=S, n=n)
        smip_B[name] = model.best_estimator_.B_
    except Exception as e:
        print(f"SMIP {name} failed: {e}")
        smip_B[name] = np.zeros_like(B_true)

iso_files = {
    'uni': "/tmp/real_LD_iso_uni.csv",
    'sgl': "/tmp/real_LD_iso_sgl.csv",
    'enet': "/tmp/real_LD_iso_enet.csv",
    'mrce': "/tmp/real_LD_iso_mrce.csv"
}

iso_B = {}
for name, f in iso_files.items():
    iso_B[name] = pd.read_csv(f, index_col=0).values

print("\n" + "="*60)
print("FINAL RECONSTRUCTION & PERFORMANCE (Real 1000G LD)")
print("="*60)

for m in ['uni', 'sgl', 'mrce']:
    print(f"\nMODEL: {m.upper()}")
    iso_key = m
    b_iso = iso_B[iso_key]
    b_smip = smip_B[m]
    
    iso_r2 = calc_r2(Y_c, X_c @ b_iso)
    smip_r2 = calc_r2(Y_c, X_c @ b_smip)
    
    iso_f1 = compute_f1(B_true, b_iso)
    smip_f1 = compute_f1(B_true, b_smip)
    
    # Recon correlation between predicted expressions
    y_iso = X_c @ b_iso
    y_smip = X_c @ b_smip
    recon = calc_r2(y_iso, y_smip)
    
    print(f"  isoTWAS (Individual) -> R2: {iso_r2:.4f} | F1: {iso_f1:.4f}")
    print(f"  SMIP    (Summary)    -> R2: {smip_r2:.4f} | F1: {smip_f1:.4f}")
    print(f"  --> Predictive Correlation (Reconstruction R2): {recon:.4f}")
    
print("\nMulti-Enet (isoTWAS only) R2:", calc_r2(Y_c, X_c @ iso_B['enet']))
