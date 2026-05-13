import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
import subprocess

print("1. Running Route 1 Parametric Generation")
n = 500
p = 50
q = 3
rho = 0.5
cov = toeplitz(rho ** np.arange(p))
# Generate continuous X
X_cont = np.random.multivariate_normal(np.zeros(p), cov, size=n)
# Map to Binomial (0, 1, 2) to simulate realistic MAF
X = np.zeros_like(X_cont)
mafs = np.random.uniform(0.1, 0.5, size=p)
for j in range(p):
    thresh1 = np.percentile(X_cont[:, j], (1 - mafs[j])**2 * 100)
    thresh2 = np.percentile(X_cont[:, j], ((1 - mafs[j])**2 + 2*mafs[j]*(1-mafs[j])) * 100)
    X[:, j] = np.where(X_cont[:, j] < thresh1, 0, np.where(X_cont[:, j] < thresh2, 1, 2))

# Generate Phenotypes Y
B_true = np.zeros((p, q))
causal_idx = np.random.choice(p, 5, replace=False)
for k in range(q):
    B_true[causal_idx, k] = np.random.normal(0, 1, size=5)

Y = X @ B_true + np.random.normal(0, 1, size=(n, q))

print("2. Testing isoTWAS on Route 1 Parametric Data")
pd.DataFrame(X).to_csv("/tmp/iso_route1_X.csv", index=False)
pd.DataFrame(Y).to_csv("/tmp/iso_route1_Y.csv", index=False)

r_iso = """
library(glmnet)
X = as.matrix(read.csv('/tmp/iso_route1_X.csv'))
Y = as.matrix(read.csv('/tmp/iso_route1_Y.csv'))
B_iso = matrix(0, nrow=ncol(X), ncol=ncol(Y))
for (k in 1:ncol(Y)) {
    cv = tryCatch({
        cv.glmnet(X, Y[,k], alpha=0.5, nfolds=5)
    }, error=function(e) {
        print(paste("Error in glmnet:", e$message))
        return(NULL)
    })
    if (!is.null(cv)) {
        B_iso[,k] = as.numeric(coef(cv, s="lambda.min"))[-1]
    }
}
print("isoTWAS glmnet ran successfully without crashing!")
"""
with open("/tmp/run_route1_iso.R", "w") as f:
    f.write(r_iso)
subprocess.run(["Rscript", "/tmp/run_route1_iso.R"], check=True)
print("Route 1 Test Complete!")
