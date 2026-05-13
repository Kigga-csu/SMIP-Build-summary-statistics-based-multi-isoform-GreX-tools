import numpy as np

def simulate_gene_data(n, p, K, architecture, h2, p_causal, p_shared, residual_corr, ld_structure="identity", seed=None):
    if seed is not None:
        np.random.seed(seed)
        
    # Generate X
    if ld_structure == "identity":
        X = np.random.randn(n, p)
    elif ld_structure == "block":
        # simple AR1 like block
        X = np.zeros((n, p))
        rho = 0.5
        for j in range(p):
            if j == 0:
                X[:, j] = np.random.randn(n)
            else:
                X[:, j] = rho * X[:, j-1] + np.sqrt(1 - rho**2) * np.random.randn(n)
    else:
        X = np.random.randn(n, p)
        
    # Standardize X
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    
    # Generate B
    B = np.zeros((p, K))
    n_causal = int(p * p_causal)
    
    if architecture == "null":
        pass
    elif architecture == "shared sparse":
        causal_snps = np.random.choice(p, n_causal, replace=False)
        for j in causal_snps:
            # Affects all isoforms
            B[j, :] = np.random.randn(K)
    elif architecture == "isoform-specific sparse":
        for k in range(K):
            causal_snps = np.random.choice(p, max(1, n_causal // K), replace=False)
            B[causal_snps, k] = np.random.randn(len(causal_snps))
    elif architecture == "switching":
        causal_snps = np.random.choice(p, n_causal, replace=False)
        for j in causal_snps:
            # sum of effects across isoforms is approx 0
            b = np.random.randn(K)
            b -= np.mean(b)
            B[j, :] = b
    else:
        # Default fallback
        causal_snps = np.random.choice(p, n_causal, replace=False)
        for j in causal_snps:
            if np.random.rand() < p_shared:
                B[j, :] = np.random.randn(K)
            else:
                k = np.random.randint(K)
                B[j, k] = np.random.randn()
                
    # Scale B to achieve h2
    # var(XB) \approx tr(B^T R B) / K
    if np.sum(np.abs(B)) > 0:
        genetic_var = np.var(X @ B, axis=0)
        mean_genetic_var = np.mean(genetic_var)
        if mean_genetic_var > 0:
            scale = np.sqrt(h2 / (1 - h2)) / np.sqrt(mean_genetic_var)
            B *= scale
            
    # Generate E
    Sigma_E = np.eye(K)
    if residual_corr > 0:
        Sigma_E = (1 - residual_corr) * np.eye(K) + residual_corr * np.ones((K, K))
        
    E = np.random.multivariate_normal(np.zeros(K), Sigma_E, size=n)
    
    # Y
    Y = X @ B + E
    Y = (Y - Y.mean(axis=0)) / Y.std(axis=0)
    
    # Recompute scaled true Sigma_E after standardization? 
    # For now, just return empirical S
    
    R = X.T @ X / n
    C = X.T @ Y / n
    S = Y.T @ Y / n
    
    return {
        "X": X, "Y": Y, "B_true": B, "Sigma_E_true": Sigma_E,
        "R": R, "C": C, "S": S
    }
