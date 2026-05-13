import os
import sys
import numpy as np
import pandas as pd
import subprocess

# Add parent directory to path to import the main smip package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from smip.pipeline import SMIPPipeline

def get_10_test_genes(data_dir):
    """Finds 10 genes with 2-5 isoforms to test."""
    annot_file = os.path.join(data_dir, "gene4transcript_annotation.csv")
    annot_df = pd.read_csv(annot_file)
    annot_df.columns = [c.lower() for c in annot_df.columns]
    
    gene_col = [c for c in annot_df.columns if 'gene' in c][0]
    transcript_col = [c for c in annot_df.columns if 'transcript' in c or 'isoform' in c][0]
    
    counts = annot_df.groupby(gene_col)[transcript_col].count()
    candidates = counts[(counts >= 2) & (counts <= 5)].index.tolist()[:10]
    
    gene_dict = {}
    for g in candidates:
        gene_dict[g] = annot_df[annot_df[gene_col] == g][transcript_col].tolist()
    return gene_dict

def extract_cis_snps(target_gene, gene_df, snp_df, window=500000):
    """Finds cis-SNPs for the target gene."""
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

def extract_matrix_data(file_path, target_ids, is_geno=False):
    """Extracts rows matching target_ids from a large tab-separated file."""
    targets = set(target_ids)
    data = {}
    samples = None
    
    with open(file_path, 'r') as f:
        header = f.readline().strip().split('\t')
        samples = header[1:] # Assume first col is ID
        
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

def run_real_data_benchmark():
    data_dir = "/Users/wangshixian/Documents/project/SMIP/data/mayo"
    print("--- 1. Loading Index Files ---")
    
    gene_pos_file = os.path.join(data_dir, "gene_position_task1.txt")
    snp_pos_file = os.path.join(data_dir, "11_snp_positions_final_data.txt")
    
    gene_df = pd.read_csv(gene_pos_file, sep='\t')
    gene_df.columns = [c.lower() for c in gene_df.columns]
    
    snp_df = pd.read_csv(snp_pos_file, sep='\t', low_memory=False)
    snp_df.rename(columns=lambda x: x.strip().lower(), inplace=True)
    snp_df['chr_clean'] = snp_df['chr'].astype(str).str.replace('chr', '')
    
    test_genes = get_10_test_genes(data_dir)
    print(f"Testing 10 Genes: {list(test_genes.keys())}")
    
    r_script = "/Users/wangshixian/Documents/project/SMIP/gemini_code/run_isotwas_individual.R"
    pipeline = SMIPPipeline(lambda_g=0.05, lambda_s=0.01)
    
    results = []
    
    for gene, isoforms in test_genes.items():
        print(f"\n========== Processing Gene: {gene} ==========")
        chrom, start, end, cis_snps = extract_cis_snps(gene, gene_df, snp_df)
        if not cis_snps:
            print("No cis-SNPs found, skipping.")
            continue
            
        cis_snps = cis_snps[:500] # Speed up
        print(f"Found {len(cis_snps)} cis-SNPs, testing {len(isoforms)} isoforms.")
        
        Y_df = extract_matrix_data(os.path.join(data_dir, "task2_expression_data.txt"), isoforms)
        X_df = extract_matrix_data(os.path.join(data_dir, "07_final_snp_matrixeqtl_data.txt"), cis_snps)
        
        common_samples = X_df.index.intersection(Y_df.index)
        if len(common_samples) == 0:
            print("No common samples, skipping.")
            continue
            
        X_df = X_df.loc[common_samples].fillna(X_df.mean())
        Y_df = Y_df.loc[common_samples].fillna(Y_df.mean())
        
        # Run SMIP Pipeline
        X_std = (X_df.values - X_df.values.mean(axis=0)) / (X_df.values.std(axis=0) + 1e-8)
        Y_std = (Y_df.values - Y_df.values.mean(axis=0)) / (Y_df.values.std(axis=0) + 1e-8)
        
        n = X_std.shape[0]
        R = (X_std.T @ X_std) / (n - 1)
        C = (X_std.T @ Y_std) / (n - 1)
        S = (Y_std.T @ Y_std) / (n - 1)
        
        summary_records = []
        for i, snp in enumerate(X_df.columns):
            for k, iso in enumerate(Y_df.columns):
                summary_records.append({"snp_id": snp, "feature_id": iso, "beta": C[i, k], "n": n})
        
        weights_smip = pipeline.fit_gene(pd.DataFrame(summary_records), R_matrix=R, ld_snps=X_df.columns.tolist(), method="beta_standardized", S_matrix=S)
        
        # Run isoTWAS
        tmp_X = f"/tmp/X_{gene}.csv"
        tmp_Y = f"/tmp/Y_{gene}.csv"
        tmp_out = f"/tmp/B_{gene}.csv"
        X_df.to_csv(tmp_X)
        Y_df.to_csv(tmp_Y)
        
        try:
            subprocess.run(f"Rscript {r_script} {tmp_X} {tmp_Y} {tmp_out}", shell=True, check=True, capture_output=True)
            iso_w = pd.read_csv(tmp_out) if os.path.exists(tmp_out) else pd.DataFrame()
            n_iso = len(iso_w)
        except Exception as e:
            n_iso = "Error"
            
        print(f"SMIP active weights: {len(weights_smip)} | isoTWAS active weights: {n_iso}")
        results.append({'gene': gene, 'smip_weights': len(weights_smip), 'isotwas_weights': n_iso})
        
    print("\n========== SUMMARY ==========")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    run_real_data_benchmark()
