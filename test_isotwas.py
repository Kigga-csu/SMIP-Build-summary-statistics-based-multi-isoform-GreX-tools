import os
import pandas as pd
import numpy as np
import subprocess

X_train = np.random.randn(100, 50)
Y_train = np.random.randn(100, 3)

out_b_file = f"/tmp/isotwas_test.csv"
X_file = out_b_file + "_X.csv"
Y_file = out_b_file + "_Y.csv"

# Add dummy names
X_df = pd.DataFrame(X_train, columns=[f"SNP_{i}" for i in range(50)])
Y_df = pd.DataFrame(Y_train, columns=[f"TX_{i}" for i in range(3)])

X_df.to_csv(X_file, index=False)
Y_df.to_csv(Y_file, index=False)

script_path = os.path.join(os.path.dirname(__file__), "gemini_code", "tests", "run_isotwas_mrce.R")
cmd = ["Rscript", script_path, X_file, Y_file, out_b_file]
res = subprocess.run(cmd, capture_output=True, text=True)

print("Return code:", res.returncode)
print("Stdout:", res.stdout)
print("Stderr:", res.stderr)
