import numpy as np

def residual_covariance(B, R, C, S):
    """
    Computes the residual covariance matrix for a given B.
    Sigma_E_hat(B) = S - C^T B - B^T C + B^T R B
    """
    Sigma = S - C.T @ B - B.T @ C + B.T @ R @ B
    # Symmetrize
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma

def loss_fixed_omega(B, R, C, Omega, lambda_r=0.0):
    """
    Computes the fixed-Omega loss:
    f(B) = 0.5 * tr{ (B^T R B - 2 B^T C) Omega } + 0.5 * lambda_r * tr(B^T B Omega)
    """
    term1 = B.T @ R @ B - 2 * B.T @ C
    loss = 0.5 * np.trace(term1 @ Omega)
    if lambda_r > 0:
        loss += 0.5 * lambda_r * np.trace(B.T @ B @ Omega)
    return loss

def grad_fixed_omega(B, R, C, Omega, lambda_r=0.0):
    """
    Computes the gradient with respect to B for fixed Omega:
    grad_B f = R B Omega - C Omega + lambda_r * B Omega
    """
    grad = R @ B @ Omega - C @ Omega
    if lambda_r > 0:
        grad += lambda_r * B @ Omega
    return grad
