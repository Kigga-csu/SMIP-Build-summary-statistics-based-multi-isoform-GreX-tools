import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.linalg import block_diag
import os

def load_ld(file_path):
    """
    Loads LD matrix from a file (.npz, .npy, .csv, .tsv).
    """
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

def nearest_psd(R, epsilon=1e-6):
    """
    Projects a symmetric matrix to the nearest Positive Semi-Definite matrix
    by enforcing a minimum eigenvalue.
    """
    R = 0.5 * (R + R.T)
    eigvals, eigvecs = eigh(R)
    
    if np.any(eigvals < epsilon):
        eigvals = np.maximum(eigvals, epsilon)
        R = eigvecs @ np.diag(eigvals) @ eigvecs.T
        R = 0.5 * (R + R.T)
    return R

def normalize_ld(R):
    """
    Normalizes a covariance matrix to a correlation matrix.
    """
    D = np.diag(1.0 / np.sqrt(np.diag(R)))
    R_norm = D @ R @ D
    return 0.5 * (R_norm + R_norm.T)

def build_snp_index(pos_file, bed_file):
    """
    Builds a mapping from SNP ID to its LD block.
    
    pos_file: TSV with columns snpid, chr, pos
    bed_file: BED with columns CHROM, Start, End
    
    Returns a DataFrame with columns: snpid, chr, pos, block_id
    """
    # Load SNP positions
    snps = pd.read_csv(pos_file, sep='\t')
    # Standardize column names if needed
    snps.rename(columns=lambda x: x.strip().lower(), inplace=True)
    
    # Load BED file
    bed = pd.read_csv(bed_file, sep='\t')
    # Standardize column names
    bed.columns = ['CHROM', 'Start', 'End']
    
    # Clean chromosome names to match (e.g., remove 'chr' prefix if mixed)
    snps['chr_clean'] = snps['chr'].astype(str).str.replace('chr', '')
    bed['CHROM_clean'] = bed['CHROM'].astype(str).str.replace('chr', '')
    
    # Sort for efficient merging (as_of or interval tree)
    snps = snps.sort_values(['chr_clean', 'pos'])
    
    block_assignments = []
    
    # Process chromosome by chromosome
    for chrom in snps['chr_clean'].unique():
        chr_snps = snps[snps['chr_clean'] == chrom]
        chr_bed = bed[bed['CHROM_clean'] == chrom].sort_values('Start')
        
        if chr_bed.empty:
            continue
            
        # Create intervals
        bins = pd.IntervalIndex.from_arrays(chr_bed['Start'], chr_bed['End'], closed='left')
        
        # Cut positions
        block_cats = pd.cut(chr_snps['pos'], bins)
        
        # Assign block ID (chr_start_end)
        block_ids = [f"{chrom}_{int(interval.left)}_{int(interval.right)}" if pd.notna(interval) else np.nan for interval in block_cats]
        
        chr_snps = chr_snps.copy()
        chr_snps['block_id'] = block_ids
        block_assignments.append(chr_snps)
        
    if not block_assignments:
        return pd.DataFrame()
        
    res = pd.concat(block_assignments)
    # Filter out SNPs that don't fall into any block
    res = res.dropna(subset=['block_id'])
    
    return res[['snpid', 'chr', 'pos', 'block_id']]

def compute_gene_ld(target_snps, genotype_file, snp_index_df):
    """
    Computes a block-diagonal LD (correlation) matrix R_g for a set of target SNPs.
    
    target_snps: list of SNP IDs
    genotype_file: path to the raw genotype matrix (.txt)
    snp_index_df: DataFrame output from build_snp_index
    
    Returns:
        R_g: Block-diagonal numpy array
        ordered_snps: The order of SNPs in R_g
    """
    # 1. Filter the index to target SNPs and sort by block to ensure block-diagonal structure
    target_idx = snp_index_df[snp_index_df['snpid'].isin(target_snps)].copy()
    target_idx = target_idx.sort_values('block_id')
    
    if target_idx.empty:
        raise ValueError("None of the target SNPs were found in the SNP index blocks.")
        
    ordered_snps = target_idx['snpid'].tolist()
    
    # 2. Extract genotype data for ordered_snps
    # Since parsing a 470MB txt file line by line for random SNPs is slow but memory-efficient,
    # we do a single pass over the file to extract the required rows.
    # In a production environment, genotype_file should be converted to Parquet/Zarr first.
    
    genotypes = {}
    with open(genotype_file, 'r') as f:
        header = f.readline() # Skip header
        target_set = set(ordered_snps)
        for line in f:
            parts = line.strip().split('\t')
            snp = parts[0]
            if snp in target_set:
                # Convert dosages, handle 'NA'
                vals = []
                for v in parts[1:]:
                    if v == 'NA':
                        vals.append(np.nan)
                    else:
                        vals.append(float(v))
                genotypes[snp] = np.array(vals)
                target_set.remove(snp)
            if not target_set:
                break # Found all
                
    # 3. Assemble and compute block-diagonal LD
    blocks = []
    
    for block_id, group in target_idx.groupby('block_id', sort=False):
        block_snps = group['snpid'].tolist()
        
        # Build X for this block
        X_b = []
        valid_snps_in_block = []
        for snp in block_snps:
            if snp in genotypes:
                X_b.append(genotypes[snp])
                valid_snps_in_block.append(snp)
                
        if not X_b:
            continue
            
        X_b = np.vstack(X_b).T  # Shape: (n_samples, p_block)
        
        # Impute missing values with column median
        col_median = np.nanmedian(X_b, axis=0)
        inds = np.where(np.isnan(X_b))
        X_b[inds] = np.take(col_median, inds[1])
        
        # Standardize
        X_b = X_b - np.mean(X_b, axis=0)
        stds = np.std(X_b, axis=0)
        # Avoid division by zero
        stds[stds == 0] = 1.0
        X_b = X_b / stds
        
        n = X_b.shape[0]
        # Calculate correlation matrix
        R_b = (X_b.T @ X_b) / (n - 1)
        
        blocks.append(R_b)
        
    if not blocks:
        raise ValueError("Failed to extract valid genotype data for the specified SNPs.")
        
    # Combine into a block diagonal matrix
    R_g = block_diag(*blocks)
    
    # Ensure strict symmetry and PSD
    R_g = nearest_psd(R_g)
    
    # The order of SNPs in R_g exactly matches ordered_snps (minus any missing from genotype file)
    final_snps = [snp for snp in ordered_snps if snp in genotypes]
    
    return R_g, final_snps
