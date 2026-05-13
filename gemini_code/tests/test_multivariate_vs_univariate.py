import os
import sys
import numpy as np
import pandas as pd

# Add parent directory to path to import the main smip package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup, SMIPSparseGroupOmega

def get_100_test_genes(data_dir):
    annot_file = os.path.join(data_dir, "gene4transcript_annotation.csv")
    annot_df = pd.read_csv(annot_file)
    annot_df.columns = [c.lower() for c in annot_df.columns]
    
    gene_col = [c for c in annot_df.columns if 'gene' in c][0]
    transcript_col = [c for c in annot_df.columns if 'transcript' in c or 'isoform' in c][0]
    
    counts = annot_df.groupby(gene_col)[transcript_col].count()
    candidates = counts[(counts >= 2) & (counts <= 5)].index.tolist()[:100]
    
    gene_dict = {}
    for g in candidates:
        gene_dict[g] = annot_df[annot_df[gene_col] == g][transcript_col].tolist()
    return gene_dict

def extract_cis_snps(target_gene, gene_df, snp_df, window=500000):
    gene_col = 'geneid'
    gene_info = gene_df[gene_df[gene_col] == target_gene]
    
    if gene_info.empty:
        return None, None, None, []
        
    chrom = str(gene_info.iloc[0]['chr']).replace('chr', '')
    start = int(gene_info.iloc[0]['left'])
    end = int(gene_info.iloc[0]['right'])
    
    cis_snps_df = snp_df[(snp_df['chr_clean'] == chrom) & 
                         (snp_df['pos'] >= start - window) & 
                         (snp_df['pos'] <= end + window)]
                         
    return chrom, start, end, cis_snps_df['snpid'].tolist()

def extract_matrix_data(file_path, target_ids):
    targets = set(target_ids)
    data = {}
    samples = None
    
    with open(file_path, 'r') as f:
        header = f.readline().strip().split('\t')
        samples = header[1:]
        
        for line in f:
            parts = line.strip().split('\t')
            row_id = parts[0]
            if row_id in targets:
                vals = [np.nan if v == 'NA' else float(v) for v in parts[1:]]
                data[row_id] = np.array(vals)
                targets.remove(row_id)
            if not targets:
                break
                
    df = pd.DataFrame(data, index=samples)
    return df

def run_benchmark():
    data_dir = "/Users/wangshixian/Documents/project/SMIP/data/mayo"
    print("--- 1. Loading Index Files ---")
    
    gene_pos_file = os.path.join(data_dir, "gene_position_task1.txt")
    snp_pos_file = os.path.join(data_dir, "11_snp_positions_final_data.txt")
    
    gene_df = pd.read_csv(gene_pos_file, sep='\t')
    gene_df.columns = [c.lower() for c in gene_df.columns]
    
    snp_df = pd.read_csv(snp_pos_file, sep='\t', low_memory=False)
    snp_df.rename(columns=lambda x: x.strip().lower(), inplace=True)
    snp_df['chr_clean'] = snp_df['chr'].astype(str).str.replace('chr', '')
    
    test_genes = get_100_test_genes(data_dir)
    print(f"Testing {len(test_genes)} Genes: {list(test_genes.keys())}\\n")
    
    results = []
    
    for gene, isoforms in test_genes.items():
        print(f"========== Processing Gene: {gene} ==========")
        chrom, start, end, cis_snps = extract_cis_snps(gene, gene_df, snp_df)
        if not cis_snps:
            print("No cis-SNPs found, skipping.\\n")
            continue
            
        cis_snps = cis_snps[:500]
        
        # Load Expression
        y_file = os.path.join(data_dir, "task2_expression_data.txt")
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
            
        # Match samples
        common_samples = X_df.index.intersection(Y_df.index)
        X_df = X_df.loc[common_samples].dropna(axis=1)
        Y_df = Y_df.loc[common_samples].dropna(axis=1)
        
        if Y_df.shape[1] < 2:
            print("Only 1 isoform has data. Skipping multivariate comparison.\\n")
            continue

        # Standardize for sufficient statistics
        X_std = (X_df - X_df.mean()) / X_df.std(ddof=1)
        Y_std = (Y_df - Y_df.mean()) / Y_df.std(ddof=1)
        
        print("  Running 5-fold Cross Validation with Fixed Grid Tuning...")
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        
        y_true_all = []
        y_pred_uni_all = []
        y_pred_sg_all = []
        y_pred_omega_all = []
        
        for train_idx, test_idx in kf.split(X_std):
            X_train, X_test = X_std.iloc[train_idx], X_std.iloc[test_idx]
            Y_train, Y_test = Y_std.iloc[train_idx], Y_std.iloc[test_idx]
            
            n_train = len(X_train)
            R_train = (X_train.T @ X_train).values / (n_train - 1)
            C_train = (X_train.T @ Y_train).values / (n_train - 1)
            S_train = (Y_train.T @ Y_train).values / (n_train - 1)
            
            # Grid for Univariate
            param_grid_uni = {
                'lambda_l1': [0.005, 0.01, 0.05],
                'lambda_l2': [0.01, 0.05, 0.1]
            }
            # Grid for Multivariate
            param_grid_multi = {
                'lambda_g': [0.01, 0.05],
                'lambda_s': [0.001, 0.005, 0.01],
                'lambda_r': [0.01, 0.05]
            }
            
            from smip.selection import SummaryGridSearchCV
            
            # Univariate Tuning
            grid_uni = SummaryGridSearchCV(SummaryUnivariateElasticNet(), param_grid_uni, mode="fixed")
            grid_uni.fit(R_train, C_train, S=S_train, n=n_train)
            model_uni = grid_uni.best_estimator_
            y_pred_uni_all.append(X_test.values @ model_uni.B_)
            
            # Sparse-Group Tuning
            grid_sg = SummaryGridSearchCV(SMIPSparseGroup(), param_grid_multi, mode="fixed")
            grid_sg.fit(R_train, C_train, S=S_train, n=n_train)
            model_sg = grid_sg.best_estimator_
            y_pred_sg_all.append(X_test.values @ model_sg.B_)
            
            # MRCE Tuning
            grid_omega = SummaryGridSearchCV(SMIPSparseGroupOmega(), param_grid_multi, mode="fixed")
            grid_omega.fit(R_train, C_train, S=S_train, n=n_train)
            model_sg_omega = grid_omega.best_estimator_
            y_pred_omega_all.append(X_test.values @ model_sg_omega.B_)
            
            y_true_all.append(Y_test.values)
            
        def calc_cv_r2(Y_true_list, Y_pred_list):
            Y_t = np.vstack(Y_true_list)
            Y_p = np.vstack(Y_pred_list)
            r2_list = []
            for k in range(Y_t.shape[1]):
                y_t_k = Y_t[:, k]
                y_p_k = Y_p[:, k]
                if np.var(y_p_k) == 0:
                    r2_list.append(0.0)
                else:
                    r2_list.append(np.corrcoef(y_t_k, y_p_k)[0, 1]**2)
            return np.mean(r2_list)
            
        r2_uni = calc_cv_r2(y_true_all, y_pred_uni_all)
        r2_sg = calc_cv_r2(y_true_all, y_pred_sg_all)
        r2_omega = calc_cv_r2(y_true_all, y_pred_omega_all)
        
        print(f"  [RESULT] Mean Isoform R2:")
        print(f"     - Univariate EN:    {r2_uni:.4f}")
        print(f"     - SMIP SG (No Corr):{r2_sg:.4f}")
        print(f"     - SMIP MRCE:        {r2_omega:.4f}")
        
        results.append({
            'Gene': gene,
            'Isoforms': Y_df.shape[1],
            'R2_Uni': r2_uni,
            'R2_SG': r2_sg,
            'R2_MRCE': r2_omega
        })
        print("\\n")

    res_df = pd.DataFrame(results)
    print("================ OVERALL BENCHMARK RESULTS ================")
    print(res_df.to_string(index=False))
    print("-----------------------------------------------------------")
    print("Mean R2 across all genes:")
    print(res_df[['R2_Uni', 'R2_SG', 'R2_MRCE']].mean())

if __name__ == "__main__":
    run_benchmark()
