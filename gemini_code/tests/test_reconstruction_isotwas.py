import os
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import time

from smip.models.univariate import SummaryUnivariateElasticNet
from smip.models.smip_sg import SMIPSparseGroup, SMIPSparseGroupOmega
from smip.selection import SummaryGridSearchCV

def get_10_test_genes(data_dir):
    annot_file = os.path.join(data_dir, "gene4transcript_annotation.csv")
    annot_df = pd.read_csv(annot_file)
    annot_df.columns = [c.lower() for c in annot_df.columns]
    gene_col = [c for c in annot_df.columns if 'gene' in c][0]
    tx_col = [c for c in annot_df.columns if 'transcript' in c or 'isoform' in c][0]
    
    sqtl_file = os.path.join(data_dir, "task3_MAYO-TCX-ADPAPSP_results.txt")
    sqtl_tx = pd.read_csv(sqtl_file, sep="\t", usecols=['gene'])['gene'].unique()
    annot_df = annot_df[annot_df[tx_col].isin(sqtl_tx)]
    
    counts = annot_df.groupby(gene_col)[tx_col].count()
    candidates = counts[(counts >= 2) & (counts <= 5)].index.tolist()[:10]
    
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
    # Return ALL SNPs in the 500kb window
    return chrom, start, end, cis_snps_df['snpid'].tolist()

def extract_matrix_data(filepath, target_cols):
    chunk_iter = pd.read_csv(filepath, sep="\t", index_col=0, chunksize=10000)
    matched_rows = []
    for chunk in chunk_iter:
        intersect = chunk.index.intersection(target_cols)
        if len(intersect) > 0:
            matched_rows.append(chunk.loc[intersect])
    if matched_rows:
        return pd.concat(matched_rows).T
    return pd.DataFrame()

def run_isotwas_r(X_df, Y_df, out_file):
    X_file = out_file + "_X.csv"
    Y_file = out_file + "_Y.csv"
    X_df.to_csv(X_file, index=False)
    Y_df.to_csv(Y_file, index=False)
    
    script_path = os.path.join(os.path.dirname(__file__), "run_isotwas_mrce.R")
    cmd = ["Rscript", script_path, X_file, Y_file, out_file]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    os.remove(X_file)
    os.remove(Y_file)
    
    if os.path.exists(out_file):
        B = pd.read_csv(out_file, index_col=0)
        return B
    return pd.DataFrame()

def evaluate_reconstruction(Y_pred_gold, Y_pred_test):
    r_vals = []
    for i in range(Y_pred_gold.shape[1]):
        yg = Y_pred_gold[:, i]
        yt = Y_pred_test[:, i]
        if np.var(yg) == 0 or np.var(yt) == 0:
            r_vals.append(0.0)
        else:
            r_vals.append(pearsonr(yg, yt)[0])
    return np.mean(r_vals)

if __name__ == "__main__":
    data_dir = "/Users/wangshixian/Documents/project/SMIP/data/mayo"
    
    print("Loading Genotype and Gene Annotations...")
    gene_df = pd.read_csv(os.path.join(data_dir, "gene_position_task1.txt"), sep="\t")
    gene_df.columns = [c.lower() for c in gene_df.columns]
    
    snp_df = pd.read_csv(os.path.join(data_dir, "11_snp_positions_final_data.txt"), sep="\t")
    snp_df.rename(columns=lambda x: x.strip().lower(), inplace=True)
    snp_df['chr_clean'] = snp_df['chr'].astype(str).str.replace('chr', '')
    
    test_genes = get_10_test_genes(data_dir)
    print(f"Testing 10 Genes for RECONSTRUCTION: {list(test_genes.keys())}\\n")
    
    results = []
    
    for gene, isoforms in test_genes.items():
        print(f"========== Processing Gene: {gene} ==========")
        chrom, start, end, cis_snps = extract_cis_snps(gene, gene_df, snp_df)
        if not cis_snps: continue
        
        y_file = os.path.join(data_dir, "task3_expression_data.txt")
        Y_df = extract_matrix_data(y_file, isoforms)
        if Y_df.empty or Y_df.shape[1] < 2: continue
            
        x_file = os.path.join(data_dir, "07_final_snp_matrixeqtl_data.txt")
        X_df = extract_matrix_data(x_file, cis_snps)
        if X_df.empty: continue
            
        common_samples = X_df.index.intersection(Y_df.index)
        X_df = X_df.loc[common_samples].dropna(axis=1)
        Y_df = Y_df.loc[common_samples].dropna(axis=1)
        if Y_df.shape[1] < 2: continue
        
        # Standardize
        n_samples = len(X_df)
        X_std = (X_df - X_df.mean()) / X_df.std(ddof=1)
        Y_std = (Y_df - Y_df.mean()) / Y_df.std(ddof=1)
        
        # 1. Run isoTWAS (Individual-level Gold Standard)
        out_b_file = f"/tmp/{gene}_B_isotwas.csv"
        print("  Running isoTWAS MRCE (Individual-level R package)...")
        t0 = time.time()
        B_isotwas_df = run_isotwas_r(X_std, Y_std, out_b_file)
        print(f"    -> Done in {time.time()-t0:.1f}s")
        if B_isotwas_df.empty:
            continue
            
        # Ensure B matrix ordering matches X_std and Y_std
        B_isotwas = B_isotwas_df.loc[X_std.columns, Y_std.columns].values
        Y_pred_gold = X_std.values @ B_isotwas
        
        # 2. Extract Summary Stats from Individual Data (Perfect summary stats)
        print("  Extracting Summary Statistics (R, C, S)...")
        R = (X_std.T @ X_std).values / (n_samples - 1)
        C = (X_std.T @ Y_std).values / (n_samples - 1)
        S = (Y_std.T @ Y_std).values / (n_samples - 1)
        
        # 3. SMIP Multivariate Reconstruction
        print("  Running SMIP MRCE (Summary-level, Auto Dynamic Tuning)...")
        grid_smip = SummaryGridSearchCV(SMIPSparseGroupOmega(), mode="auto", n_points=50)
        grid_smip.fit(R, C, S=S, n=n_samples)
        B_smip = grid_smip.best_estimator_.B_
        Y_pred_smip = X_std.values @ B_smip
        
        # 4. Univariate Reconstruction
        print("  Running Univariate EN (Summary-level, Auto Dynamic Tuning)...")
        grid_uni = SummaryGridSearchCV(SummaryUnivariateElasticNet(), mode="auto", n_points=50)
        grid_uni.fit(R, C, S=S, n=n_samples)
        B_uni = grid_uni.best_estimator_.B_
        Y_pred_uni = X_std.values @ B_uni
        
        # 5. Evaluate Reconstruction Fidelity (Correlation with Gold Standard Predictions)
        rec_smip = evaluate_reconstruction(Y_pred_gold, Y_pred_smip)
        rec_uni = evaluate_reconstruction(Y_pred_gold, Y_pred_uni)
        
        print(f"  [RESULT] Reconstruction Accuracy (Correlation with isoTWAS Predictions):")
        print(f"     - SMIP MRCE (Summary Multivariate): {rec_smip:.4f}")
        print(f"     - SUMMIT EN (Summary Univariate):   {rec_uni:.4f}")
        
        results.append({
            'Gene': gene,
            'Isoforms': Y_std.shape[1],
            'Rec_SMIP': rec_smip,
            'Rec_Uni': rec_uni
        })
        
    print("\\n================ RECONSTRUCTION BENCHMARK RESULTS ================")
    if results:
        res_df = pd.DataFrame(results)
        print(res_df.to_string(index=False))
        print("-" * 60)
        print("Mean Reconstruction Correlation across all genes:")
        print(res_df[['Rec_SMIP', 'Rec_Uni']].mean())
        
        out_csv = os.path.join(data_dir, "..", "gemini_code", "tests", "isotwas_reconstruction_results.csv")
        res_df.to_csv(out_csv, index=False)
        print(f"\\nResults saved to: {out_csv}")
