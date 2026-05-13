import os
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup, SMIPSparseGroupOmega
from smip.models.smip_msusie import SMIPMSuSiE
from smip.selection import SummaryGridSearchCV

def get_30_sqtl_genes(data_dir):
    """Find 30 genes that have sQTL summary data and multiple isoforms."""
    annot_file = os.path.join(data_dir, "gene4transcript_annotation.csv")
    annot_df = pd.read_csv(annot_file)
    annot_df.columns = [c.lower() for c in annot_df.columns]
    gene_col = [c for c in annot_df.columns if 'gene' in c][0]
    tx_col = [c for c in annot_df.columns if 'transcript' in c or 'isoform' in c][0]
    
    # Load sQTL results
    sqtl_file = os.path.join(data_dir, "task3_MAYO-TCX-ADPAPSP_results.txt")
    # Just read the first chunk to find available transcripts
    sqtl_tx = pd.read_csv(sqtl_file, sep="\t", usecols=['gene'])['gene'].unique()
    
    # Filter annot_df to only transcripts in sQTL
    annot_df = annot_df[annot_df[tx_col].isin(sqtl_tx)]
    
    counts = annot_df.groupby(gene_col)[tx_col].count()
    candidates = counts[(counts >= 2) & (counts <= 5)].index.tolist()[:30]
    
    gene_dict = {}
    for g in candidates:
        gene_dict[g] = annot_df[annot_df[gene_col] == g][tx_col].tolist()
    return gene_dict

def extract_cis_snps(target_gene, gene_df, snp_df, window=500000):
    gene_info = gene_df[gene_df['geneid'] == target_gene]
    if gene_info.empty:
        return None, None, None, []
    
    chrom = str(gene_info.iloc[0]['chr']).replace('chr', '')
    start = int(gene_info.iloc[0]['left'])
    end = int(gene_info.iloc[0]['right'])
    
    cis_snps_df = snp_df[(snp_df['chr_clean'] == chrom) & 
                         (snp_df['pos'] >= start - window) & 
                         (snp_df['pos'] <= end + window)]
                         
    return chrom, start, end, cis_snps_df['snpid'].tolist()

def extract_matrix_data(filepath, target_cols):
    chunk_iter = pd.read_csv(filepath, sep="\t", index_col=0, chunksize=10000)
    matched_rows = []
    for chunk in chunk_iter:
        intersect = chunk.index.intersection(target_cols)
        if len(intersect) > 0:
            matched_rows.append(chunk.loc[intersect])
    if matched_rows:
        df = pd.concat(matched_rows)
        return df.T
    return pd.DataFrame()

def load_sqtl_summary(sqtl_file, cis_snps, isoforms):
    """Load sQTL Z-scores (t-stat) for the given SNPs and isoforms to build C matrix."""
    # We will read chunks and filter
    chunk_iter = pd.read_csv(sqtl_file, sep="\t", chunksize=100000)
    matched = []
    cis_snps_set = set(cis_snps)
    iso_set = set(isoforms)
    
    for chunk in chunk_iter:
        m = chunk[chunk['SNP'].isin(cis_snps_set) & chunk['gene'].isin(iso_set)]
        if not m.empty:
            matched.append(m)
            
    if not matched:
        return pd.DataFrame()
        
    res = pd.concat(matched)
    
    # Pivot to create SNP x Isoform matrix of t-stats
    # t-stat is approximately Z-score
    C_df = res.pivot(index='SNP', columns='gene', values='t-stat').fillna(0.0)
    
    # Ensure all requested SNPs and isoforms are present
    for snp in cis_snps:
        if snp not in C_df.index:
            C_df.loc[snp] = 0.0
    for iso in isoforms:
        if iso not in C_df.columns:
            C_df[iso] = 0.0
            
    C_df = C_df.loc[cis_snps, isoforms]
    return C_df

if __name__ == "__main__":
    data_dir = "/Users/wangshixian/Documents/project/SMIP/data/mayo"
    
    # 1. Load Gene & SNP Annotations
    print("Loading Genotype and Gene Annotations...")
    gene_df = pd.read_csv(os.path.join(data_dir, "gene_position_task1.txt"), sep="\t")
    gene_df.columns = [c.lower() for c in gene_df.columns]
    
    snp_df = pd.read_csv(os.path.join(data_dir, "11_snp_positions_final_data.txt"), sep="\t")
    snp_df.rename(columns=lambda x: x.strip().lower(), inplace=True)
    snp_df['chr_clean'] = snp_df['chr'].astype(str).str.replace('chr', '')
    
    test_genes = get_30_sqtl_genes(data_dir)
    print(f"Testing {len(test_genes)} Genes: {list(test_genes.keys())}\\n")
    
    results = []
    
    for gene, isoforms in test_genes.items():
        print(f"========== Processing Gene: {gene} ==========")
        chrom, start, end, cis_snps = extract_cis_snps(gene, gene_df, snp_df)
        if not cis_snps:
            print("No cis-SNPs found, skipping.\\n")
            continue
            
        print(f"  Found {len(cis_snps)} cis-SNPs in 1Mb window.")
        
        # Load Expression
        y_file = os.path.join(data_dir, "task3_expression_data.txt")
        Y_df = extract_matrix_data(y_file, isoforms)
        if Y_df.empty or Y_df.shape[1] < 2:
            print("Not enough expression data, skipping.\\n")
            continue
            
        # Load Genotype
        x_file = os.path.join(data_dir, "07_final_snp_matrixeqtl_data.txt")
        X_df = extract_matrix_data(x_file, cis_snps)
        if X_df.empty:
            print("No valid genotype data, skipping.\\n")
            continue
            
        # Match samples for individual level test
        common_samples = X_df.index.intersection(Y_df.index)
        X_df = X_df.loc[common_samples].dropna(axis=1)
        Y_df = Y_df.loc[common_samples].dropna(axis=1)
        
        # Intersect SNPs that are both in annotation and actually in X_df
        cis_snps = list(X_df.columns)
        
        # Load sQTL Summary Statistics
        sqtl_file = os.path.join(data_dir, "task3_MAYO-TCX-ADPAPSP_results.txt")
        Z_df = load_sqtl_summary(sqtl_file, cis_snps, Y_df.columns)
        
        if Z_df.empty:
            print("No sQTL summary data found for this gene, skipping.\\n")
            continue
            
        # Standardize Individual Data
        n_samples = len(X_df)
        X_std = (X_df - X_df.mean()) / X_df.std(ddof=1)
        Y_std = (Y_df - Y_df.mean()) / Y_df.std(ddof=1)
        
        # Construct summary statistics matrices
        # 1. R matrix from individual data
        R_train = (X_std.T @ X_std).values / (n_samples - 1)
        
        # 2. C matrix from sQTL summary stats
        # Z-score approx C * sqrt(n)
        C_train = Z_df.values / np.sqrt(n_samples)
        
        # 3. S matrix from individual data
        S_train = (Y_std.T @ Y_std).values / (n_samples - 1)
        
        print("  Running Model Tuning (Summary Data) and Testing (Individual Data)...")
        
        # Parameter Grids
        param_grid_uni = {'lambda_l1': [0.005, 0.01, 0.05], 'lambda_l2': [0.01, 0.05, 0.1]}
        param_grid_multi = {'lambda_g': [0.01, 0.05], 'lambda_s': [0.001, 0.005, 0.01], 'lambda_r': [0.01, 0.05]}
        
        try:
            # Univariate Tuning
            grid_uni = SummaryGridSearchCV(SummaryUnivariateElasticNet(), param_grid_uni, mode="fixed")
            grid_uni.fit(R_train, C_train, S=S_train, n=n_samples)
            B_uni = grid_uni.best_estimator_.B_
            
            # Sparse-Group Tuning
            grid_sg = SummaryGridSearchCV(SMIPSparseGroup(), param_grid_multi, mode="fixed")
            grid_sg.fit(R_train, C_train, S=S_train, n=n_samples)
            B_sg = grid_sg.best_estimator_.B_
            
            # MSuSiE (No tuning needed, fully Bayesian)
            model_msusie = SMIPMSuSiE(L=10)
            model_msusie.fit(R_train, C_train, S=S_train, n=n_samples)
            B_msusie = model_msusie.B_
            
            # Predict on full individual data
            Y_pred_uni = X_std.values @ B_uni
            Y_pred_sg = X_std.values @ B_sg
            Y_pred_msusie = X_std.values @ B_msusie
            
            def calc_mean_r2(Y_true, Y_pred):
                r2_list = []
                for k in range(Y_true.shape[1]):
                    if np.var(Y_pred[:, k]) == 0:
                        r2_list.append(0.0)
                    else:
                        r2_list.append(np.corrcoef(Y_true.iloc[:, k], Y_pred[:, k])[0, 1]**2)
                return np.mean(r2_list)
                
            r2_uni = calc_mean_r2(Y_std, Y_pred_uni)
            r2_sg = calc_mean_r2(Y_std, Y_pred_sg)
            r2_msusie = calc_mean_r2(Y_std, Y_pred_msusie)
            
            print("  [RESULT] Mean Isoform R2 (In-sample evaluation):")
            print(f"     - Univariate EN:    {r2_uni:.4f}")
            print(f"     - SMIP SG:          {r2_sg:.4f}")
            print(f"     - SMIP MSuSiE:      {r2_msusie:.4f}")
            
            results.append({
                'Gene': gene,
                'Isoforms': Y_std.shape[1],
                'SNPs': len(cis_snps),
                'R2_Uni': r2_uni,
                'R2_SG': r2_sg,
                'R2_MSuSiE': r2_msusie
            })
            
        except Exception as e:
            print(f"  [ERROR] Model fitting failed: {e}")
            
    print("\\n================ OVERALL sQTL BENCHMARK RESULTS ================")
    if results:
        res_df = pd.DataFrame(results)
        print(res_df.to_string(index=False))
        print("-" * 60)
        print("Mean R2 across all genes:")
        print(res_df[['R2_Uni', 'R2_SG', 'R2_MSuSiE']].mean())
        res_df.to_csv(os.path.join(data_dir, "..", "gemini_code", "tests", "sqtl_benchmark_results.csv"), index=False)
    else:
        print("No valid results collected.")
