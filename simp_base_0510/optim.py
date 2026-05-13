import numpy as np
from scipy.sparse.linalg import eigsh
from smip.objectives import loss_fixed_omega, grad_fixed_omega

def prox_sparse_group_rows(Z, alpha_l1, alpha_group):
    """
    Computes the proximal operator for sparse-group penalty (row-wise).
    
    1. Elementwise soft threshold:
       W_jk = sign(Z_jk) * max(|Z_jk| - alpha_l1, 0)
    2. Row group shrink:
       if ||W_j||_2 <= alpha_group: B_j = 0
       else: B_j = (1 - alpha_group / ||W_j||_2) * W_j
    """
    # 1. Soft thresholding
    W = np.sign(Z) * np.maximum(np.abs(Z) - alpha_l1, 0)
    
    # 2. Group soft thresholding (row-wise)
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    
    B = np.zeros_like(W)
    mask = (row_norms > alpha_group).flatten()
    if np.any(mask):
        B[mask, :] = (1.0 - alpha_group / row_norms[mask]) * W[mask, :]
        
    return B

def get_max_eigenvalue(M, add_floor=1e-3):
    """
    Safely computes the maximum eigenvalue.
    """
    if M.shape[0] == 1:
        return np.abs(M[0, 0]) + add_floor
    try:
        vals, _ = eigsh(M, k=1, which='LM')
        return np.max(np.abs(vals)) + add_floor
    except:
        # Fallback to power iteration
        v = np.random.randn(M.shape[1], 1)
        v = v / np.linalg.norm(v)
        for _ in range(50):
            Mv = M @ v
            v = Mv / np.linalg.norm(Mv)
        return np.abs((v.T @ M @ v)[0, 0]) + add_floor

def fit_sparse_group_fista(R, C, Omega, lambda_g, lambda_s, lambda_r, max_iter=5000, tol=1e-6, warm_start=None):
    """
    FISTA solver for fixed-Omega sparse-group SMIP.
    """
    p, K = C.shape
    
    # Lipschitz estimate
    lambda_max_R = get_max_eigenvalue(R)
    lambda_max_Omega = get_max_eigenvalue(Omega)
    L = lambda_max_R * lambda_max_Omega + lambda_r * lambda_max_Omega
    
    if warm_start is not None:
        B = warm_start.copy()
    else:
        B = np.zeros((p, K))
        
    Y = B.copy()
    t = 1.0
    
    objective_trace = []
    
    for i in range(max_iter):
        B_old = B.copy()
        
        # Gradient step at Y
        grad = grad_fixed_omega(Y, R, C, Omega, lambda_r)
        Z = Y - grad / L
        
        # Proximal step
        B = prox_sparse_group_rows(Z, alpha_l1=lambda_s / L, alpha_group=lambda_g / L)
        
        # Objective monitoring
        # (Technically we should evaluate at B, but to save cost we might evaluate less often,
        # here we do it every iteration for robustness as p is typically not huge in QTLs)
        # Smooth loss
        smooth_loss = loss_fixed_omega(B, R, C, Omega, lambda_r)
        
        # Penalties
        row_norms = np.linalg.norm(B, axis=1)
        pen_g = lambda_g * np.sum(row_norms)
        pen_s = lambda_s * np.sum(np.abs(B))
        
        obj = smooth_loss + pen_g + pen_s
        objective_trace.append(obj)
        
        # Convergence check
        if i > 0:
            rel_obj = np.abs(objective_trace[-2] - obj) / (1e-8 + np.abs(objective_trace[-2]))
            if rel_obj < tol:
                break
                
        # FISTA momentum update
        t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2.0
        Y = B + ((t - 1.0) / t_next) * (B - B_old)
        t = t_next
        
    diagnostics = {
        "iterations": i + 1,
        "converged": i + 1 < max_iter,
        "final_objective": objective_trace[-1] if len(objective_trace) > 0 else np.nan,
        "L": L
    }
        
    return B, objective_trace, diagnostics
