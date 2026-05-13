import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def run_ld_validation():
    # File paths
    data_dir = "/Users/wangshixian/Documents/project/SMIP/data/mayo"
    pos_file = os.path.join(data_dir, "11_snp_positions_final_data.txt")
    bed_file = os.path.join(data_dir, "lddetect_1KG_EUR_hg38.bed")
    geno_file = os.path.join(data_dir, "07_final_snp_matrixeqtl_data.txt")
    
    output_dir = "/Users/wangshixian/Documents/project/SMIP/gemini_code"
    cache_dir = os.path.join(output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    cache_file = os.path.join(cache_dir, "ld_test_subset.npz")
    
    if os.path.exists(cache_file):
        print("Loading cached data...")
        data = np.load(cache_file, allow_pickle=True)
        X = data['X']
        snps = data['snps']
        block_ids = data['block_ids']
        block_bounds = data['block_bounds']
    else:
        print("Cache not found. Parsing raw data...")
        
        # 1. Region Selection
        bed = pd.read_csv(bed_file, sep='\t')
        bed.columns = ['CHROM', 'Start', 'End']
        bed['CHROM_clean'] = bed['CHROM'].astype(str).str.replace('chr', '')
        bed_chr1 = bed[bed['CHROM_clean'] == '1'].sort_values('Start').reset_index(drop=True)
        
        # Select 5 adjacent blocks, away from centromere. Let's pick blocks 20 to 24.
        selected_blocks = bed_chr1.iloc[20:25]
        print("Selected LD Blocks:")
        print(selected_blocks)
        
        block_intervals = pd.IntervalIndex.from_arrays(selected_blocks['Start'], selected_blocks['End'], closed='left')
        
        # 2. Parse positions
        print("Parsing SNP positions...")
        snps_df = pd.read_csv(pos_file, sep='\t')
        snps_df.rename(columns=lambda x: x.strip().lower(), inplace=True)
        snps_df['chr_clean'] = snps_df['chr'].astype(str).str.replace('chr', '')
        snps_chr1 = snps_df[snps_df['chr_clean'] == '1'].copy()
        
        # Assign blocks
        cats = pd.cut(snps_chr1['pos'], block_intervals)
        snps_chr1['block'] = cats
        snps_target = snps_chr1.dropna(subset=['block']).copy()
        
        # Sort by block then pos
        snps_target = snps_target.sort_values(['block', 'pos'])
        
        target_snp_ids = snps_target['snpid'].tolist()
        target_snp_set = set(target_snp_ids)
        target_snp_to_block = dict(zip(snps_target['snpid'], snps_target['block']))
        
        print(f"Found {len(target_snp_ids)} SNPs in the selected region.")
        
        # 3. Extract Genotypes
        print("Extracting genotypes from matrix eQTL file (this may take a minute)...")
        genotypes = {}
        with open(geno_file, 'r') as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split('\t')
                snp = parts[0]
                if snp in target_snp_set:
                    vals = []
                    for v in parts[1:]:
                        vals.append(np.nan if v == 'NA' else float(v))
                    genotypes[snp] = np.array(vals)
                    target_snp_set.remove(snp)
                if not target_snp_set:
                    break
        
        # Filter SNPs that were actually found
        final_snps = []
        final_blocks = []
        X_list = []
        
        for snp in target_snp_ids:
            if snp in genotypes:
                final_snps.append(snp)
                # Keep track of block assignment as string
                interval = target_snp_to_block[snp]
                final_blocks.append(f"{int(interval.left)}_{int(interval.right)}")
                X_list.append(genotypes[snp])
                
        X = np.vstack(X_list).T  # Shape: (n_samples, p_snps)
        snps = np.array(final_snps)
        block_ids = np.array(final_blocks)
        
        # Compute block boundaries (indices in the sorted array)
        unique_blocks = []
        block_bounds = [] # pairs of (start_idx, end_idx)
        
        current_block = block_ids[0]
        start_idx = 0
        for i, b in enumerate(block_ids):
            if b != current_block:
                block_bounds.append((start_idx, i))
                unique_blocks.append(current_block)
                current_block = b
                start_idx = i
        block_bounds.append((start_idx, len(block_ids)))
        unique_blocks.append(current_block)
        
        print(f"Extracted {len(snps)} SNPs. Saving cache...")
        np.savez_compressed(cache_file, X=X, snps=snps, block_ids=block_ids, block_bounds=block_bounds)

    print(f"Data ready: {X.shape[0]} samples, {X.shape[1]} SNPs.")
    
    # Impute missing with mean
    print("Imputing and Standardizing...")
    col_means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_means, inds[1])
    
    # Standardize
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_std[X_std == 0] = 1.0
    X_scaled = (X - X_mean) / X_std
    
    print("Computing Correlation Matrix...")
    n = X_scaled.shape[0]
    R = (X_scaled.T @ X_scaled) / (n - 1)
    
    # Convert to r^2
    R2 = R ** 2
    
    # 4. Visual Validation
    print("Plotting heatmap...")
    fig, ax = plt.subplots(figsize=(10, 10))
    # Use a colormap where 0 is light and 1 is dark
    cax = ax.imshow(R2, cmap='Reds', vmin=0, vmax=1.0)
    
    # Add block outlines
    for (start_idx, end_idx) in block_bounds:
        width = end_idx - start_idx
        rect = patches.Rectangle((start_idx - 0.5, start_idx - 0.5), width, width, 
                                 linewidth=2, edgecolor='blue', facecolor='none', zorder=2)
        ax.add_patch(rect)
        
    ax.set_title("LD ($r^2$) Heatmap with lddetect Block Boundaries", fontsize=16)
    ax.set_xlabel("SNP Index", fontsize=12)
    ax.set_ylabel("SNP Index", fontsize=12)
    fig.colorbar(cax, fraction=0.046, pad=0.04, label="$r^2$")
    
    plot_path = os.path.join(output_dir, "ld_validation_heatmap.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    print(f"Plot saved to {plot_path}")
    
    # 5. Quantitative Validation
    print("\n--- Quantitative Validation ---")
    within_r2 = []
    adjacent_r2 = []
    
    p = R2.shape[0]
    
    # Compute masks
    within_mask = np.zeros((p, p), dtype=bool)
    for (start_idx, end_idx) in block_bounds:
        within_mask[start_idx:end_idx, start_idx:end_idx] = True
    # Remove diagonal
    np.fill_diagonal(within_mask, False)
    
    adjacent_mask = np.zeros((p, p), dtype=bool)
    for i in range(len(block_bounds) - 1):
        s1, e1 = block_bounds[i]
        s2, e2 = block_bounds[i+1]
        adjacent_mask[s1:e1, s2:e2] = True
        adjacent_mask[s2:e2, s1:e1] = True
        
    within_vals = R2[within_mask]
    adjacent_vals = R2[adjacent_mask]
    
    if len(within_vals) > 0:
        print(f"WITHIN-BLOCK ($r^2$):")
        print(f"  Pairs count: {len(within_vals)}")
        print(f"  Mean $r^2$:  {np.mean(within_vals):.4f}")
        print(f"  95th pctl:   {np.percentile(within_vals, 95):.4f}")
        
    if len(adjacent_vals) > 0:
        print(f"\nADJACENT-BLOCK ($r^2$):")
        print(f"  Pairs count: {len(adjacent_vals)}")
        print(f"  Mean $r^2$:  {np.mean(adjacent_vals):.4f}")
        print(f"  95th pctl:   {np.percentile(adjacent_vals, 95):.4f}")

    print("\nValidation complete. The drop-off in correlation outside the blue boxes should be visually and quantitatively obvious.")

if __name__ == "__main__":
    run_ld_validation()
