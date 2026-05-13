import numpy as np
from smip.simulation import simulate_gene_data

def test_summary_likelihood_equivalence():
    """
    Test that individual-level loss and summary loss differ only by a constant.
    """
    n, p, K = 500, 50, 3
    data = simulate_gene_data(n, p, K, "shared sparse", 0.1, 0.1, 1.0, 0.0, seed=42)
    X, Y, R, C, S = data["X"], data["Y"], data["R"], data["C"], data["S"]
    
    # random B
    np.random.seed(123)
    B = np.random.randn(p, K)
    
    individual_loss = np.linalg.norm(Y - X @ B, 'fro')**2 / (2 * n)
    summary_loss = 0.5 * np.trace(B.T @ R @ B) - np.trace(B.T @ C)
    
    diff = individual_loss - summary_loss
    expected_diff = 0.5 * np.trace(S)
    
    assert np.isclose(diff, expected_diff), f"Diff: {diff}, Expected: {expected_diff}"

def test_omega_summary_likelihood_equivalence():
    """
    Test that Omega-weighted individual and summary losses match.
    """
    n, p, K = 500, 50, 3
    data = simulate_gene_data(n, p, K, "shared sparse", 0.1, 0.1, 1.0, 0.0, seed=42)
    X, Y, R, C, S = data["X"], data["Y"], data["R"], data["C"], data["S"]
    
    np.random.seed(123)
    B = np.random.randn(p, K)
    
    # random PSD Omega
    A = np.random.randn(K, K)
    Omega = A.T @ A + np.eye(K)
    
    res = Y - X @ B
    individual_loss_omega = 0.5 * np.trace(Omega @ (res.T @ res / n))
    
    summary_loss_omega = 0.5 * np.trace(Omega @ (S - C.T @ B - B.T @ C + B.T @ R @ B))
    
    assert np.isclose(individual_loss_omega, summary_loss_omega), \
        f"Indiv: {individual_loss_omega}, Summary: {summary_loss_omega}"
