import numpy as np
import pandas as pd
import subprocess
from smip.models.smip_sg import SMIPSparseGroup
from smip.selection import SummaryGridSearchCV
from scipy.stats import pearsonr

print("1. Extracting Cleaned Mayo Genotype (Simulated for pipeline test)")
np.random.seed(42)
# Simulate 100 samples, 50 SNPs as if extracted from Mayo
G = np.random.binomial(2, 0.3, size=(100, 50))
pd.DataFrame(G).to_csv("/tmp/G_mayo.csv", index=False)

print("2. Running MOSTWAS::simGeno in R to expand to N=500")
r_code = """
library(MOSTWAS)
G = read.csv('/tmp/G_mayo.csv')
Z = simGeno(G, 500)
write.csv(Z, '/tmp/X_sim.csv', row.names=FALSE)
"""
with open("/tmp/run_simgeno.R", "w") as f:
    f.write(r_code)
subprocess.run(["Rscript", "/tmp/run_simgeno.R"], check=True)

print("3. Generating Phenotypes Y (Pleiotropy Scenario A)")
X_sim = pd.read_csv("/tmp/X_sim.csv").values
n, p = X_sim.shape
q = 3 # 3 isoforms
B_true = np.zeros((p, q))
# Pleiotropic causal SNPs (prop_shared = 1.0 for these 5 SNPs)
causal_idx = np.random.choice(p, 5, replace=False)
for k in range(q):
    B_true[causal_idx, k] = np.random.normal(0, 1, size=5)

Y_sim = X_sim @ B_true + np.random.normal(0, 1, size=(n, q))

print("4. Splitting 80/20 Train/Test")
n_train = int(n * 0.8)
X_train, Y_train = X_sim[:n_train], Y_sim[:n_train]
X_test, Y_test = X_sim[n_train:], Y_sim[n_train:]

print("5. Running SMIP (EBIC on Train)")
# Standardize
X_c = (X_train - X_train.mean(0)) / X_train.std(0, ddof=1)
X_c[np.isnan(X_c)] = 0
Y_c = (Y_train - Y_train.mean(0)) / Y_train.std(0, ddof=1)

R = (X_c.T @ X_c) / (n_train - 1)
C = (X_c.T @ Y_c) / (n_train - 1)
S = (Y_c.T @ Y_c) / (n_train - 1)

smip_model = SummaryGridSearchCV(SMIPSparseGroup(), mode='auto', n_points=5)
smip_model.fit(R, C, S=S, n=n_train)
B_smip = smip_model.best_estimator_.B_

# Test Evaluate
X_test_c = (X_test - X_train.mean(0)) / X_train.std(0, ddof=1)
X_test_c[np.isnan(X_test_c)] = 0
Y_pred_smip = X_test_c @ B_smip

r2_smip = []
for k in range(q):
    if np.var(Y_pred_smip[:, k]) > 0:
        r2_smip.append(pearsonr(Y_test[:, k], Y_pred_smip[:, k])[0]**2)
    else:
        r2_smip.append(0.0)

print(f"SMIP Test R2: {np.mean(r2_smip):.4f}")

print("6. Running isoTWAS (5-CV on Train)")
pd.DataFrame(X_train).to_csv("/tmp/iso_X_train.csv", index=False)
pd.DataFrame(Y_train).to_csv("/tmp/iso_Y_train.csv", index=False)

r_iso = """
library(glmnet)
X = as.matrix(read.csv('/tmp/iso_X_train.csv'))
Y = as.matrix(read.csv('/tmp/iso_Y_train.csv'))
B_iso = matrix(0, nrow=ncol(X), ncol=ncol(Y))
for (k in 1:ncol(Y)) {
    cv = cv.glmnet(X, Y[,k], alpha=0.5, nfolds=5)
    B_iso[,k] = as.numeric(coef(cv, s="lambda.min"))[-1]
}
write.csv(B_iso, '/tmp/B_iso.csv', row.names=FALSE)
"""
with open("/tmp/run_iso.R", "w") as f:
    f.write(r_iso)
subprocess.run(["Rscript", "/tmp/run_iso.R"], check=True)

B_iso = pd.read_csv("/tmp/B_iso.csv").values
Y_pred_iso = X_test_c @ B_iso

r2_iso = []
for k in range(q):
    if np.var(Y_pred_iso[:, k]) > 0:
        r2_iso.append(pearsonr(Y_test[:, k], Y_pred_iso[:, k])[0]**2)
    else:
        r2_iso.append(0.0)

print(f"isoTWAS Test R2: {np.mean(r2_iso):.4f}")
print("Route 2 Test Complete!")
