import numpy as np
from scipy.linalg import pinvh

def shrink_covariance(S: np.ndarray, method: str = 'diagonal', eta: float = 0.1) -> np.ndarray:
    """Shrinkage estimator for covariance matrix to ensure well-conditioned inversion."""
    p = S.shape[0]
    if method == 'diagonal':
        target = np.diag(np.diag(S))
    else:
        target = np.eye(p) * np.mean(np.diag(S))
    return (1 - eta) * S + eta * target

def safe_inverse_psd(S: np.ndarray, ridge_eps: float = 1e-6) -> np.ndarray:
    """Safely invert a PSD matrix using pseudo-inverse and ridge regularization."""
    p = S.shape[0]
    S_safe = S + ridge_eps * np.eye(p)
    return pinvh(S_safe)
