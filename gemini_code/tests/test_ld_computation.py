import os
import sys
import numpy as np

# Add parent directory to path to import smip
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from smip import ld

def test_ld_architecture():
    data_dir = "/Users/wangshixian/Documents/project/SMIP/data/mayo"
    pos_file = os.path.join(data_dir, "11_snp_positions_final_data.txt")
    bed_file = os.path.join(data_dir, "lddetect_1KG_EUR_hg38.bed")
    geno_file = os.path.join(data_dir, "07_final_snp_matrixeqtl_data.txt")
    
    print("Building SNP index from bed file and positions...")
    snp_index = ld.build_snp_index(pos_file, bed_file)
    print(f"Index built. Mapped {len(snp_index)} SNPs to blocks.")
    
    # Pick a few target SNPs from the top of the pos file just for testing
    target_snps = ['rs3094315', 'rs3131972', 'rs12184312', 'rs114525117', 'rs12562034', 'rs59066358']
    
    print(f"Computing LD for {len(target_snps)} target SNPs...")
    R_g, final_snps = ld.compute_gene_ld(target_snps, geno_file, snp_index)
    
    print("Computation successful!")
    print("Final SNPs:", final_snps)
    print("R_g shape:", R_g.shape)
    print("R_g snippet:\n", R_g[:3, :3])

if __name__ == "__main__":
    test_ld_architecture()
