import numpy as np
import pandas as pd
from smip.stats import build_C_from_summary
from smip.ld import align_ld_to_summary, nearest_psd
from smip.models.smip_sg import SMIPSparseGroup

class SMIPPipeline:
    """
    The main API wrapper for the Summary-level Multivariate Isoform Prediction (SMIP) framework.
    It handles data alignment, sufficient statistics conversion, and optimization in one go.
    """
    def __init__(self, lambda_g=0.01, lambda_s=0.001, lambda_r=0.005, max_iter=5000, tol=1e-6):
        """
        Initializes the SMIP Pipeline.
        
        Parameters:
        -----------
        lambda_g : float
            Group-Lasso penalty (controls sharing of genetic signals across isoforms).
        lambda_s : float
            L1 penalty (controls isoform-specific sparsity).
        lambda_r : float
            Ridge penalty for regularization and PSD safety.
        max_iter : int
            Maximum iterations for the FISTA solver.
        tol : float
            Convergence tolerance.
        """
        self.model = SMIPSparseGroup(
            lambda_g=lambda_g, 
            lambda_s=lambda_s, 
            lambda_r=lambda_r, 
            max_iter=max_iter, 
            tol=tol
        )
        self.diagnostics_ = {}
        
    def fit_gene(self, summary_df, R_matrix, ld_snps, S_matrix=None, method="z_sqrt_n"):
        """
        Fits the SMIP model for a single gene to compute multi-response weights.
        
        Parameters:
        -----------
        summary_df : pd.DataFrame
            Long-format summary statistics. 
            Required columns: 'snp_id', 'feature_id' (e.g., isoform ID), and either 'z' & 'n', or 'beta'.
        R_matrix : np.ndarray
            LD correlation matrix for the SNPs.
        ld_snps : list or np.ndarray
            List of SNP IDs exactly matching the rows/cols of R_matrix.
        S_matrix : np.ndarray, optional
            Isoform residual covariance matrix. If None, it assumes an Identity matrix (uncorrelated).
        method : str
            Conversion method to build C. Options: 'z_sqrt_n', 'z_exact', 'beta_standardized'.
            
        Returns:
        --------
        weights_df : pd.DataFrame
            A clean dataframe containing the non-zero estimated weights ready for downstream TWAS.
            Columns: ['snp_id', 'feature_id', 'weight']
        """
        # 1. Build Sufficent Statistics (C matrix) from raw summary tables
        C, summary_snps, features, n_matrix = build_C_from_summary(summary_df, method=method)
        
        # 2. Align LD matrix to match the exact order of SNPs in the summary data
        try:
            R_aligned = align_ld_to_summary(R_matrix, ld_snps, summary_snps)
        except ValueError as e:
            raise ValueError(f"LD Alignment Failed: {e}. Please ensure the LD matrix covers all SNPs in summary_df.")
            
        # 3. Ensure Strict Positive-Semi Definiteness for FISTA stability
        R_aligned = nearest_psd(R_aligned)
        
        # 4. Fit the Sparse-Group FISTA Model
        self.model.fit(R_aligned, C, S=S_matrix)
        B_est = self.model.B_
        self.diagnostics_ = self.model.diagnostics_
        
        # 5. Extract Non-Zero Weights into a clean DataFrame
        results = []
        p, K = B_est.shape
        for i in range(p):
            for k in range(K):
                if B_est[i, k] != 0:
                    results.append({
                        "snp_id": summary_snps[i],
                        "feature_id": features[k],
                        "weight": B_est[i, k]
                    })
                    
        weights_df = pd.DataFrame(results)
        if weights_df.empty:
            weights_df = pd.DataFrame(columns=["snp_id", "feature_id", "weight"])
            
        return weights_df

    def get_diagnostics(self):
        """Returns the diagnostics (convergence status, iterations, L-constant) of the last fit."""
        return self.diagnostics_
