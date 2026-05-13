import numpy as np
import pandas as pd
from scipy.linalg import eigh

def load_ld(file_path):
    """Loads LD matrix from a file (.npz, .npy, .csv, .tsv)."""
    if file_path.endswith('.npz'):
        data = np.load(file_path)
        return data['R'], list(data['snps'])
    elif file_path.endswith('.npy'):
        R = np.load(file_path)
        return R, None
    elif file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
        return df.values, list(df.index)
    elif file_path.endswith('.tsv'):
        df = pd.read_csv(file_path, sep='\t', index_col=0)
        return df.values, list(df.index)
    else:
        raise ValueError("Unsupported format. Use .npz, .npy, .csv, or .tsv")

def align_ld_to_summary(R, ld_snps, summary_snps):
    """
    Aligns the LD matrix R to the SNP order in the summary statistics.
    Returns the aligned R matrix.
    """
    if ld_snps is None:
        raise ValueError("LD SNPs must be provided for alignment.")

    ld_snp_to_idx = {snp: i for i, snp in enumerate(ld_snps)}

    indices = []
    for snp in summary_snps:
        if snp in ld_snp_to_idx:
            indices.append(ld_snp_to_idx[snp])
        else:
            raise ValueError(f"SNP {snp} found in summary but not in LD matrix.")

    R_aligned = R[np.ix_(indices, indices)]
    return R_aligned

def shrink_ld(R, rho):
    """
    Shrinks LD matrix towards the identity matrix.
    R_rho = (1 - rho) R + rho I
    """
    p = R.shape[0]
    return (1 - rho) * R + rho * np.eye(p)

def nearest_psd(A, epsilon=1e-6, max_iter=500, tol=1e-8):
    """
    Nearest correlation matrix via Higham (2002) Dykstra alternating projections.

    Preserves diag(A) = 1 exactly throughout — unlike eigenvalue clipping, which
    shifts diagonal entries and produces an invalid correlation matrix.

    Reference: Higham, N.J. (2002). Computing the nearest correlation matrix — a
    problem from finance. IMA J. Numer. Anal., 22(3), 329-343.
    """
    n = A.shape[0]
    Y = A.copy()
    dS = np.zeros_like(A)          # Dykstra correction

    for _ in range(max_iter):
        R_k = Y - dS
        vals, vecs = eigh(R_k)
        vals_clipped = np.maximum(vals, epsilon)
        X_k = vecs @ np.diag(vals_clipped) @ vecs.T
        dS = X_k - R_k             # update Dykstra correction
        Y_new = X_k.copy()
        np.fill_diagonal(Y_new, 1.0)  # project onto unit-diagonal set
        if np.linalg.norm(Y_new - Y, 'fro') < tol:
            Y = Y_new
            break
        Y = Y_new

    result = 0.5 * (Y + Y.T)
    np.fill_diagonal(result, 1.0)
    return result

def normalize_ld(R):
    """Normalizes a covariance matrix to a correlation matrix."""
    D = np.diag(1.0 / np.sqrt(np.diag(R)))
    R_norm = D @ R @ D
    return 0.5 * (R_norm + R_norm.T)
