import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from smip.models.smip_sg import SMIPSparseGroup
from smip.selection import SummaryGridSearchCV
from benchmark_smip_vs_isotwas import simulate_data

X_train, Y_train, X_test, Y_test, B_true = simulate_data(n_train=1000, n_test=1000, p=500, n_tx=3, p_c=0.02, h2g=0.05, seed=42)
n = X_train.shape[0]
R = (X_train.T @ X_train) / (n - 1)
C = (X_train.T @ Y_train) / (n - 1)
S = (Y_train.T @ Y_train) / (n - 1)

model = SummaryGridSearchCV(SMIPSparseGroup, {'lambda_g': [0.1], 'lambda_s': [0.1]}, df_method='element', gamma=0.5)
model.fit(R, C, S, n=n)
print(model.cv_results_)
