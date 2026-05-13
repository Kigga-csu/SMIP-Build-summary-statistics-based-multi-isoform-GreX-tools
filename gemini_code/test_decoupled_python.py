import numpy as np
import pandas as pd
from smip.models.smip_sg import SMIPSparseGroup
from smip.selection import SummaryGridSearchCV

# Simulate Data
np.random.seed(42)
n = 500
p = 100
K = 3

X = np.random.randn(n, p)

# p_share = 0, strong and weak signals
B_true = np.zeros((p, K))
B_true[0:3, 0] = [1.5, -1.2, 0.8]   # Target 0: Strong
B_true[3:6, 1] = [0.3, -0.4, 0.2]   # Target 1: Weak
B_true[6:9, 2] = [0.8, -0.6, 0.7]   # Target 2: Medium

Y_clean = X @ B_true
Y = Y_clean + np.random.randn(n, K) * 0.5

# Compute Summary Stats
R = (X.T @ X) / (n - 1)
C = (X.T @ Y) / (n - 1)
S = (Y.T @ Y) / (n - 1)

param_grid = {
    'lambda_g': [0.1, 0.05, 0.01],
    'lambda_s': [0.05, 0.01, 0.005],
    'lambda_r': [0.01]
}

print("Running Standard SGL (Joint Lambda)...")
grid_standard = SummaryGridSearchCV(
    estimator=SMIPSparseGroup(),
    param_grid=param_grid,
    mode="fixed",
    decoupled_stage2=False
)
grid_standard.fit(R, C, S, n)
B_standard = grid_standard.best_estimator_.B_

print("Running Decoupled SGL (Stage 2 Ridge)...")
grid_decoupled = SummaryGridSearchCV(
    estimator=SMIPSparseGroup(),
    param_grid=param_grid,
    mode="fixed",
    decoupled_stage2=True
)
grid_decoupled.fit(R, C, S, n)
B_decoupled = grid_decoupled.best_estimator_.B_

print("\n--- B_true (First 10 SNPs) ---")
print(np.round(B_true[:10], 3))

print("\n--- B_standard (First 10 SNPs) ---")
print(np.round(B_standard[:10], 3))

print("\n--- B_decoupled (First 10 SNPs) ---")
print(np.round(B_decoupled[:10], 3))

print("\n--- Metrics ---")
for name, B_est in [("Standard", B_standard), ("Decoupled", B_decoupled)]:
    mse_B = np.mean((B_true - B_est)**2)
    pred_Y = X @ B_est
    r2_Y = [np.corrcoef(Y[:, k], pred_Y[:, k])[0, 1]**2 if np.std(pred_Y[:, k]) > 0 else 0 for k in range(K)]
    fp = np.sum((B_est[9:, :] != 0))
    print(f"{name}: MSE_B={mse_B:.4f}, Mean R2={np.mean(r2_Y):.4f}, False Positives={fp}")

