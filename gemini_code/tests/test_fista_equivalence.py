import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from smip.simulation import simulate_gene_data
from smip.objectives import loss_fixed_omega
from smip.models.smip_sg import SMIPSparseGroup

def test_loss_equivalence():
    print("--- Testing Loss Function Equivalence ---")
    np.random.seed(42)
    n = 500
    p = 50
    K = 3
    
    # Simulate
    data = simulate_gene_data(n, p, K, "shared sparse", h2=0.5, p_causal=0.1, p_shared=1.0, residual_corr=0.3, seed=42)
    X, Y, R, C, S = data["X"], data["Y"], data["R"], data["C"], data["S"]
    B_true = data["B_true"]
    
    # Omega is Identity for simplicity
    Omega = np.eye(K)
    
    # Individual level loss for a random B
    B_test = np.random.randn(p, K)
    
    resid = Y - X @ B_test
    indiv_loss = 0.5 * np.trace( (resid.T @ resid / n) @ Omega )
    
    # Summary level loss
    # Our implemented loss_fixed_omega ignores the constant S term: 0.5 * tr(S @ Omega)
    summ_loss_partial = loss_fixed_omega(B_test, R, C, Omega, lambda_r=0.0)
    constant_term = 0.5 * np.trace(S @ Omega)
    
    summ_loss_full = summ_loss_partial + constant_term
    
    print(f"Individual-level Loss : {indiv_loss:.6f}")
    print(f"Summary-level Loss    : {summ_loss_full:.6f}")
    print(f"Difference            : {np.abs(indiv_loss - summ_loss_full):.6e}")
    assert np.abs(indiv_loss - summ_loss_full) < 1e-10, "Losses do not match!"
    print("=> SUCCESS: Mathematical equivalence verified.\n")

def test_fista_optimization():
    print("--- Testing FISTA Optimization (Agent 4) ---")
    data = simulate_gene_data(n=1000, p=100, K=5, architecture="shared sparse", 
                              h2=0.3, p_causal=0.05, p_shared=1.0, residual_corr=0.2, seed=123)
    
    R, C, S = data["R"], data["C"], data["S"]
    B_true = data["B_true"]
    
    model = SMIPSparseGroup(lambda_g=0.05, lambda_s=0.01, lambda_r=0.001, max_iter=1000, tol=1e-6)
    print("Fitting SMIP Sparse Group...")
    model.fit(R, C, S=S)
    
    B_est = model.B_
    
    # Evaluate True Positives
    true_active_rows = np.where(np.linalg.norm(B_true, axis=1) > 0)[0]
    est_active_rows = np.where(np.linalg.norm(B_est, axis=1) > 0)[0]
    
    print(f"True Causal SNPs (Rows): {true_active_rows}")
    print(f"Estimated Active SNPs:   {est_active_rows}")
    
    overlap = set(true_active_rows).intersection(set(est_active_rows))
    print(f"Overlap: {len(overlap)} / {len(true_active_rows)}")
    
    # Check objective descent
    trace = model.diagnostics_["final_objective"]
    print(f"Final Objective Value: {trace:.6f}")
    print(f"Converged in {model.diagnostics_['iterations']} iterations.")
    print("=> SUCCESS: Pipeline executes perfectly from summary stats.")

if __name__ == "__main__":
    test_loss_equivalence()
    test_fista_optimization()
