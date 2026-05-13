import numpy as np
import pandas as pd
import subprocess
import os

class Route3Simulator:
    def __init__(self, n_samples=500, q_isoforms=3):
        self.n = n_samples
        self.q = q_isoforms
        self.X_full = None
        self.X_obs = None
        self.Y = None
        self.B_true = None

    def generate_base_genotype(self):
        """Uses MOSTWAS::simGeno to simulate N realistic genotypes from Mayo seeds"""
        print("-> Generating base genotypes via simGeno (Mayo LD)...")
        np.random.seed(42)
        # We simulate a "seed" Mayo-like matrix for standalone testing. 
        # In the final version, this can read the real mayo_small.txt
        G_seed = np.random.binomial(2, 0.3, size=(100, 200)) # 200 SNPs
        pd.DataFrame(G_seed).to_csv("/tmp/G_mayo_seed.csv", index=False)
        
        r_code = f"""
        library(MOSTWAS)
        G = read.csv('/tmp/G_mayo_seed.csv')
        Z = simGeno(G, {self.n})
        write.csv(Z, '/tmp/X_sim_route3.csv', row.names=FALSE)
        """
        with open("/tmp/run_simgeno.R", "w") as f:
            f.write(r_code)
        subprocess.run(["Rscript", "/tmp/run_simgeno.R"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        self.X_full = pd.read_csv("/tmp/X_sim_route3.csv").values
        self.X_obs = self.X_full.copy()
        print(f"-> Generated X shape: {self.X_full.shape}")

    def scenario_A_pleiotropy(self, prop_shared=1.0, h2=0.5):
        """Scenario A: Targets SMIP-SG. High pleiotropy across isoforms."""
        print(f"-> Generating Scenario A (Pleiotropy, prop_shared={prop_shared})")
        p = self.X_full.shape[1]
        self.B_true = np.zeros((p, self.q))
        
        n_causal = 10
        # Select causal SNPs
        causal_idx = np.random.choice(p, n_causal, replace=False)
        n_shared = int(n_causal * prop_shared)
        
        shared_idx = causal_idx[:n_shared]
        indep_idx = causal_idx[n_shared:]
        
        # Shared SNPs affect all isoforms
        for idx in shared_idx:
            self.B_true[idx, :] = np.random.normal(0, 1, size=self.q)
            
        # Independent SNPs affect only 1 isoform randomly
        for idx in indep_idx:
            iso_target = np.random.randint(0, self.q)
            self.B_true[idx, iso_target] = np.random.normal(0, 1)
            
        self._generate_phenotype_with_h2(h2)

    def scenario_B_coexpression(self, nongenetic_corr=0.8, h2=0.5):
        """Scenario B: Targets SMIP-MRCE. High environmental co-expression."""
        print(f"-> Generating Scenario B (Co-expression, corr={nongenetic_corr})")
        p = self.X_full.shape[1]
        self.B_true = np.zeros((p, self.q))
        
        # Independent causal SNPs
        for k in range(self.q):
            idx = np.random.choice(p, 3, replace=False)
            self.B_true[idx, k] = np.random.normal(0, 1, size=3)
            
        # Generate correlated noise
        cov_matrix = np.ones((self.q, self.q)) * nongenetic_corr
        np.fill_diagonal(cov_matrix, 1.0)
        
        genetic_comp = self.X_full @ self.B_true
        noise_comp = np.random.multivariate_normal(np.zeros(self.q), cov_matrix, size=self.n)
        
        # Scale to match h2
        var_g = np.var(genetic_comp, axis=0)
        var_e = var_g * (1 - h2) / h2
        # Avoid division by zero
        var_e[var_e == 0] = 1.0 
        
        noise_comp_scaled = noise_comp * np.sqrt(var_e / np.var(noise_comp, axis=0))
        self.Y = genetic_comp + noise_comp_scaled

    def scenario_C_infinitesimal(self, coverage=0.05, h2_inf_prop=0.8, h2_total=0.5, qc_missing_rate=0.71):
        """Scenario C: Targets SMIP-Inf. Micro-polygenic background + QC Missingness."""
        print(f"-> Generating Scenario C (Infinitesimal, cov={coverage}, inf_prop={h2_inf_prop}, missing={qc_missing_rate})")
        p = self.X_full.shape[1]
        self.B_true = np.zeros((p, self.q))
        
        for k in range(self.q):
            # 1. Sparse Large Effects
            n_sparse = max(1, int(p * 0.01)) # 1% sparse
            sparse_idx = np.random.choice(p, n_sparse, replace=False)
            sparse_effects = np.random.normal(0, 1e-2, size=n_sparse)
            
            # 2. Infinitesimal Background Effects
            n_inf = max(2, int(p * coverage))
            avail_p = list(set(range(p)) - set(sparse_idx))
            inf_idx = np.random.choice(avail_p, n_inf, replace=False)
            
            # MAF-dependent variance (v = [2p(1-p)]^-0.38)
            mafs = np.mean(self.X_full[:, inf_idx], axis=0) / 2.0
            # Bound MAF to avoid extreme values
            mafs = np.clip(mafs, 0.01, 0.99)
            variances = (2 * mafs * (1 - mafs)) ** -0.38
            
            inf_effects = np.random.normal(0, np.sqrt(variances))
            # Scale inf to have ~100x smaller SD than sparse
            inf_effects = inf_effects * (1e-4 / np.std(inf_effects))
            
            # Embed effects
            B_sparse = np.zeros(p)
            B_sparse[sparse_idx] = sparse_effects
            B_inf = np.zeros(p)
            B_inf[inf_idx] = inf_effects
            
            # Scale to match requested h2 proportion
            G_sparse = self.X_full @ B_sparse
            G_inf = self.X_full @ B_inf
            
            if np.var(G_sparse) > 0 and np.var(G_inf) > 0:
                G_sparse_scaled = G_sparse * np.sqrt((h2_total * (1 - h2_inf_prop)) / np.var(G_sparse))
                G_inf_scaled = G_inf * np.sqrt((h2_total * h2_inf_prop) / np.var(G_inf))
            else:
                G_sparse_scaled = G_sparse
                G_inf_scaled = G_inf
            
            # Total phenotype
            noise = np.random.normal(0, np.sqrt(1 - h2_total), size=self.n)
            self.Y = np.zeros((self.n, self.q)) if self.Y is None else self.Y
            self.Y[:, k] = G_sparse_scaled + G_inf_scaled + noise
            self.B_true[:, k] = B_sparse + B_inf
            
        # 3. Simulate QC Missingness: Drop 71% of the Infinitesimal SNPs from observed X
        all_inf_idx = np.where(np.abs(self.B_true).sum(axis=1) > 0)[0]
        # Sort out true sparse to avoid dropping them
        drop_candidates = [i for i in all_inf_idx if np.max(np.abs(self.B_true[i, :])) < 1e-3]
        n_drop = int(len(drop_candidates) * qc_missing_rate)
        if n_drop > 0:
            drop_idx = np.random.choice(drop_candidates, n_drop, replace=False)
            keep_mask = np.ones(p, dtype=bool)
            keep_mask[drop_idx] = False
            self.X_obs = self.X_full[:, keep_mask]
            self.B_true = self.B_true[keep_mask, :]
            print(f"   [QC] Masked {n_drop} micro-effect SNPs. Observed SNPs: {self.X_obs.shape[1]}/{p}")
            
    def scenario_D_finemapping(self, h2=0.5):
        """Scenario D: Targets SMIP-MSuSiE. 1-3 strong causals in High LD."""
        print("-> Generating Scenario D (Sparse Fine-mapping in Strong LD)")
        p = self.X_full.shape[1]
        self.B_true = np.zeros((p, self.q))
        
        # Calculate empirical LD
        R_emp = np.corrcoef(self.X_full.T)
        np.fill_diagonal(R_emp, 0)
        # Find the SNP with the highest absolute correlation sum (the center of the densest LD block)
        ld_density = np.sum(np.abs(R_emp) > 0.6, axis=1)
        densest_snp = np.argmax(ld_density)
        
        # Get its highly correlated neighbors
        neighbors = np.where(np.abs(R_emp[densest_snp]) > 0.6)[0]
        if len(neighbors) < 2:
            neighbors = np.argsort(np.abs(R_emp[densest_snp]))[-5:] # fallback
            
        for k in range(self.q):
            # Place 1 strong causal signal exactly in the center of the dense LD block
            causal_idx = np.random.choice(neighbors, 1)[0]
            self.B_true[causal_idx, k] = np.random.normal(0, 10) # Huge effect
            
        self._generate_phenotype_with_h2(h2)

    def _generate_phenotype_with_h2(self, h2):
        genetic_comp = self.X_full @ self.B_true
        var_g = np.var(genetic_comp, axis=0)
        var_e = var_g * (1 - h2) / h2
        var_e[var_e == 0] = 1.0
        noise = np.random.normal(0, 1, size=(self.n, self.q)) * np.sqrt(var_e)
        self.Y = genetic_comp + noise

if __name__ == "__main__":
    print("=== Route 3 Simulator Blueprint Created ===")
    sim = Route3Simulator(n_samples=500, q_isoforms=3)
    sim.generate_base_genotype()
    
    sim.scenario_A_pleiotropy()
    sim.scenario_B_coexpression()
    sim.scenario_C_infinitesimal()
    sim.scenario_D_finemapping()
    print("All scenarios generated successfully in memory!")
