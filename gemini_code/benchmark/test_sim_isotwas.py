import os
import subprocess
import pandas as pd
import numpy as np

def test_pipeline():
    work_dir = "/Users/wangshixian/Documents/project/SMIP/gemini_code/benchmark"
    os.chdir(work_dir)
    
    # 1. Generate data
    print("Generating simulated data using generate_isotwas_sim.R...")
    cmd_gen = [
        "Rscript", "generate_isotwas_sim.R",
        "100", "20", "500", "3", "0.05", "0.5", "0.1", "0.2", "."
    ]
    subprocess.run(cmd_gen, check=True)
    
    # 2. Load and split
    print("Loading generated data...")
    X = pd.read_csv("sim_X.csv")
    Y = pd.read_csv("sim_Y.csv")
    B = pd.read_csv("sim_B.csv")
    
    X_train = X.iloc[:80]
    Y_train = Y.iloc[:80]
    X_test = X.iloc[80:]
    Y_test = Y.iloc[80:]
    
    X_train.to_csv("X_train_tmp.csv", index=True)
    Y_train.to_csv("Y_train_tmp.csv", index=True)
    
    # 3. Test compute_isotwas
    print("Testing compute_isotwas...")
    cmd_iso = [
        "Rscript", "run_compute_isotwas.R",
        "X_train_tmp.csv", "Y_train_tmp.csv", "B_est_isotwas_tmp.csv"
    ]
    res = subprocess.run(cmd_iso, capture_output=True, text=True)
    
    print("STDOUT:")
    print(res.stdout)
    if res.stderr:
        print("STDERR:")
        print(res.stderr)
        
    if os.path.exists("B_est_isotwas_tmp.csv"):
        B_est = pd.read_csv("B_est_isotwas_tmp.csv", index_col=0)
        print("Successfully generated B_est from compute_isotwas!")
        print(f"Shape: {B_est.shape}")
        print("Non-zero entries:", np.sum(np.abs(B_est.values) > 1e-8))
    else:
        print("compute_isotwas failed to produce output.")

if __name__ == "__main__":
    test_pipeline()
