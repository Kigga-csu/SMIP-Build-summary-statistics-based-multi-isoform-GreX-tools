import numpy as np

def helmert_basis(K):
    """
    Constructs a Helmert orthonormal basis for K dimensions.
    The first vector is proportional to the all-ones vector.
    The remaining K-1 vectors represent orthogonal contrast axes.
    """
    H = np.zeros((K, K))
    H[:, 0] = 1.0 / np.sqrt(K)
    for i in range(1, K):
        H[:i, i] = 1.0 / np.sqrt(i * (i + 1))
        H[i, i] = -i / np.sqrt(i * (i + 1))
        # H[i+1:, i] = 0 (already zero)
    return H

def abundance_usage_transform(C, S):
    """
    Transforms abundance summary statistics to orthogonal abundance + usage summary statistics.
    
    Parameters:
    C : ndarray of shape (p, K)
        QTL summary statistics matrix.
    S : ndarray of shape (K, K)
        Isoform covariance matrix.
        
    Returns:
    C_U : ndarray of shape (p, K)
        Transformed summary statistics.
    S_U : ndarray of shape (K, K)
        Transformed covariance matrix.
    H : ndarray of shape (K, K)
        Orthogonal transform matrix.
    """
    K = S.shape[0]
    H = helmert_basis(K)
    
    C_U = C @ H
    S_U = H.T @ S @ H
    
    return C_U, S_U, H

def usage_contrast_transform(C, S, basis="helmert"):
    """
    Transforms abundance summary statistics to usage contrast-only axes.
    
    Parameters:
    C : ndarray of shape (p, K)
    S : ndarray of shape (K, K)
    basis : str
        Currently only "helmert" is supported.
        
    Returns:
    C_U : ndarray of shape (p, K-1)
    S_U : ndarray of shape (K-1, K-1)
    A : ndarray of shape (K, K-1)
    """
    K = S.shape[0]
    if basis == "helmert":
        H = helmert_basis(K)
        A = H[:, 1:]
    else:
        raise ValueError(f"Unknown basis: {basis}")
        
    C_U = C @ A
    S_U = A.T @ S @ A
    
    return C_U, S_U, A
