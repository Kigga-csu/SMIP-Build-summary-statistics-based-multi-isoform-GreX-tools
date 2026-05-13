import numpy as np

def prox_sparse_group_rows(Z, alpha_l1, alpha_group):
    # 1. Soft thresholding
    W = np.sign(Z) * np.maximum(np.abs(Z) - alpha_l1, 0)
    
    # 2. Group soft thresholding (row-wise)
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    
    B = np.zeros_like(W)
    mask = (row_norms > alpha_group).flatten()
    if np.any(mask):
        B[mask, :] = (1.0 - alpha_group / row_norms[mask]) * W[mask, :]
        
    return B

# Suppose the gradient descent brings Z to this state:
Z = np.array([
    [5.0, -2.0, 0.5],  # Strong for K1, moderate for K2, weak for K3
    [0.1,  0.2, 0.0]   # Noise
])

print("Original Z:")
print(Z)
print("\nAfter prox_sparse_group_rows (lambda_s=0.5, lambda_g=2.0):")
B = prox_sparse_group_rows(Z, 0.5, 2.0)
print(B)

