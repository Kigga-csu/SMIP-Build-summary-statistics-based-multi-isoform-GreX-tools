import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import pandas as pd
import numpy as np
from smip.models.smip_msusie import SMIPMSuSiE

X = pd.read_csv("sim_X.csv").values
Y = pd.read_csv("sim_Y.csv").values
n_train = 500
X_train = X[:n_train]
Y_train = Y[:n_train]

X_train = (X_train - X_train.mean(axis=0)) / (X_train.std(axis=0) + 1e-8)
Y_train = (Y_train - Y_train.mean(axis=0)) / (Y_train.std(axis=0) + 1e-8)

R_train = np.corrcoef(X_train, rowvar=False)
p_act = X_train.shape[1]
K = Y_train.shape[1]
C = np.zeros((p_act, K))
for k in range(K):
    for j in range(p_act):
        C[j, k] = np.corrcoef(X_train[:, j], Y_train[:, k])[0, 1]

msusie = SMIPMSuSiE(L=5, infinitesimal=False, verbose=True)
msusie.fit(R_train, C, n=n_train)

print("Max PIP in python:", msusie.get_pip().max())
print("Max abs B in python:", np.abs(msusie.B_).max())
