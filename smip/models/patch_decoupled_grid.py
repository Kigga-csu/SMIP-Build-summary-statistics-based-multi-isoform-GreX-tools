with open("smip_susie_decoupled.py", "r") as f:
    content = f.read()

content = content.replace(
"""    def __init__(
        self,
        n,
        L=5,
        pip_threshold=0.1,
        lambda_l1=0.0,
        lambda_l2=0.05,
        infinitesimal=False,
        max_iter=500,
        verbose=False,
    ):
        super().__init__()
        self.n = n
        self.L = L
        self.pip_threshold = pip_threshold
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.infinitesimal = infinitesimal
        self.max_iter = max_iter
        self.verbose = verbose""",
"""    def __init__(
        self,
        n,
        L=5,
        pip_threshold=0.1,
        lambda_l2_grid=None,
        infinitesimal=False,
        max_iter=500,
        verbose=False,
    ):
        super().__init__()
        self.n = n
        self.L = L
        self.pip_threshold = pip_threshold
        self.lambda_l2_grid = lambda_l2_grid if lambda_l2_grid is not None else [0.1, 0.05, 0.01, 0.0]
        self.infinitesimal = infinitesimal
        self.max_iter = max_iter
        self.verbose = verbose"""
)

new_fit = """        # ── Stage 2: Univariate Elastic Net / Ridge for weight estimation ───
        if self.verbose:
            print(f"Stage 2: Running Univariate estimation on {len(active_idx)} SNPs...")
            
        # Subset matrices
        R_active = R[np.ix_(active_idx, active_idx)]
        C_active = C[active_idx, :]
        
        # Internal Grid Search via EBIC
        from smip.selection import _ebic_summary
        best_ebic = np.inf
        best_B_active = None
        best_lambda = None
        
        for lam2 in self.lambda_l2_grid:
            unien = SummaryUnivariateElasticNet(lambda_l1=0.0, lambda_l2=lam2)
            unien.fit(R_active, C_active)
            B_test = unien.B_
            
            # Since df_method='element' for univariate
            df = np.sum(np.abs(B_test) > 1e-8)
            
            # Compute EBIC manually
            # Res SS = trace(S - 2 C^T B + B^T R B)
            term1 = S if S is not None else np.eye(K)
            term2 = C_active.T @ B_test
            term3 = B_test.T @ R_active @ B_test
            res_SS = np.trace(term1 - 2*term2 + term3)
            
            # n * log(res_SS) + df * log(n) + 2 * gamma * log(p_active * K choose df)
            n_eff = self.n
            # simple version
            bic = n_eff * np.log(max(res_SS, 1e-12)) + df * np.log(n_eff)
            if bic < best_ebic:
                best_ebic = bic
                best_B_active = B_test
                best_lambda = lam2
                
        if self.verbose:
            print(f"  -> Best lambda_l2: {best_lambda}")

        # Map weights back to the full matrix
        self.B_[active_idx, :] = best_B_active
        
        self.pip_combined_ = pip_combined
        self.active_idx_ = active_idx
        return self"""

import re
content = re.sub(r'# ── Stage 2: Univariate Elastic Net.*return self', new_fit, content, flags=re.DOTALL)

with open("smip_susie_decoupled.py", "w") as f:
    f.write(content)
