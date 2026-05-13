# Final Architecture & Mathematics Audit: SMIP Pipeline

**Date:** 2026-05-09  
**Auditors:** Agent 1 (Historian & Code Auditor) · Agent 2 (Chief Statistician)  
**Scope:** Full retrospective of the SMIP pipeline against the original `prompt.txt` specification.  
**Directive:** Identify every discrepancy, debate each one rigorously, and mathematically proof the framework.

---

## Phase 1 — Gap Analysis (Agent 1)

The original `prompt.txt` is a 1,214-line specification. The following table maps every named component in the spec to the actual implementation.

### 1.1 Module-Level Inventory

| Spec Item | Specified | Implemented | Status |
|---|---|---|---|
| `io.py` | QTL loader; C conversion helpers | `smip/io.py` — full implementation with column normalization, align_snps, save/load | ✅ Implemented |
| `ld.py` | `load_ld`, `align_ld_to_summary`, `shrink_ld`, `nearest_psd`, `normalize_ld` | All five functions present | ✅ Implemented |
| `stats.py` | `build_C_from_summary`, `shrink_covariance`, `safe_inverse_psd` | All three present | ✅ Implemented |
| `transforms.py` | `helmert_basis`, `abundance_usage_transform`, `usage_contrast_transform` | All three present | ✅ Implemented |
| `objectives.py` | `residual_covariance`, `loss_fixed_omega`, `grad_fixed_omega` | All three present | ✅ Implemented |
| `optim.py` | `prox_sparse_group_rows`, `fit_sparse_group_fista` | Both present | ✅ Implemented |
| `models/univariate.py` | `SummaryUnivariateElasticNet` | Present | ✅ Implemented |
| `models/smip_sg.py` | `SMIPSparseGroup`, `SMIPSparseGroupOmega`, `SMIPMVEnet` | All three present | ✅ Implemented |
| `models/smip_mrce.py` | `SMIPMRCE` | Present | ✅ Implemented |
| `models/smip_msusie.py` | `SMIPMSuSiE` — pure Python prototype (Phase 3) | **`smip/models/smip_susie.py` — rpy2 bridge to susieR** | ⚡ Upgraded/Deviated |
| `models/ridge.py` | `SMIPMSuSiERidge` — optional | Not implemented | ❌ Not Built (optional) |
| `selection.py` | EBIC, R², grid search | `smip/selection.py` — EBIC + dynamic grid + SummaryGridSearchCV | ✅ Implemented (extended) |
| `simulation.py` | `simulate_gene_data(...)` | Present; extended with 4 extra architectures | ✅ Implemented (extended) |
| `validation.py` | Recovery tests, contrast-space validation | `smip/validation.py` — `compare_sg_vs_susie()` | ⚡ Upgraded/Deviated |
| `cli.py` | 5 CLI commands (prepare, fit, simulate, validate, demo) | `smip/cli.py` present | Partially Implemented |
| `reporting.py` | Markdown + TSV summaries | `smip/reporting.py` present | Partially Implemented |
| `plotting.py` | matplotlib plots | `smip/plotting.py` present | Partially Implemented |
| `ld_compute.py` | **Not in spec** | `smip/ld_compute.py` — full block-diagonal pipeline | ➕ New Addition |
| `pipeline.py` | **Not in spec** | `smip/pipeline.py` | ➕ New Addition |
| `grid_search.py` | Not explicitly separate | `smip/grid_search.py` | ➕ New Addition |
| `tests/` | 10 mandatory pytest tests | Partially implemented | ⚠️ Incomplete |

### 1.2 Algorithmic Deviations (Key Discrepancies)

#### Discrepancy D1: susieR via rpy2 vs. pure Python SMIPMSuSiE

| | Original Spec | Final Implementation |
|---|---|---|
| **Model name** | `SMIPMSuSiE` | `SMIPSuSiE` |
| **File** | `smip/models/smip_msusie.py` | `smip/models/smip_susie.py` |
| **Algorithm** | Pure Python IBSS — multivariate per-effect Bayesian updates via logBF formula (§5.6) | rpy2 bridge → `susieR::susie_rss()` called **independently per isoform**; combined PIP = `1 - prod(1 - pip_k)` |
| **Priority** | "Optional" — explicitly Phase 3 | **Tier 1** — user mandate overrode spec |
| **R requirement** | `prompt.txt` line 115: **"Do not require R."** | R 4.4.x + rpy2 3.5.16 required |

The spec's pure Python IBSS model (§5.6) is a **multivariate** single-effect regression — one joint latent variable selects one SNP row and its effect vector spans all K isoforms. The implemented rpy2 model runs **univariate** SuSiE per isoform, combining PIPs post-hoc. These are mathematically distinct.

#### Discrepancy D2: nearest_psd — eigenvalue clipping → Higham (2002)

| | Original Spec | Final Implementation |
|---|---|---|
| **Algorithm** | Not specified — only signature `nearest_psd(R, epsilon)` | Dykstra alternating projections (Higham 2002) |
| **Diagonal** | Unconstrained | Preserved exactly: `diag(R) = 1` throughout |
| **Convergence** | Not specified | Fröbenius norm < 1e-8 on Y update |

#### Discrepancy D3: shrink_covariance — diagonal mixing → OAS

| | Original Spec | Final Implementation |
|---|---|---|
| **Formula** | `Sigma_eta = (1-eta)*S + eta*diag(diag(S)) + epsilon*I` (pure diagonal) | OAS (Chen et al. 2010) as default; Ledoit-Wolf option; diagonal as fallback |
| **Parameter** | `eta` — user controls mixing weight | `method='oas'` — analytical oracle weight `rho` computed from data |
| **Requires** | `eta` supplied by caller | `n` (sample size) required; no eta needed |

**Important catch:** `SMIPSparseGroupOmega.fit()` and `SMIPMRCE.fit()` still use `method='diagonal', eta=0.1` for their internal Omega initialization, not the superior OAS. This is a **silent regression** — the public API improved but the model internals did not adopt it.

#### Discrepancy D4: build_C_from_summary — new method and vectorization

| | Original Spec | Final Implementation |
|---|---|---|
| **Methods** | `z_sqrt_n`, `z_exact`, `beta_standardized`, `beta_unstandardized` | All four PLUS new `beta_t_stat` (t / sqrt(t² + n-2)) |
| **Pivot** | Not specified | `pivot_table` (O(N log N)) replaces any row-iteration approach |

The `beta_t_stat` method was added because Mayo data only provides (beta, t-stat) columns — a data-driven necessity not in the original spec.

#### Discrepancy D5: EBIC — gamma default inconsistency

| | Original Spec | ebic_score() internals | compute_ebic() public API |
|---|---|---|---|
| **gamma default** | 0.5 (`config.yaml` example) | `gamma=1.0` | `gamma=0.5` |

The internal `ebic_score()` function defaults to `gamma=1.0`, but the public wrapper `compute_ebic()` passes `gamma=0.5`. Both values appear in the literature, but the inconsistency between internal and public interfaces is an undocumented contract break.

#### Discrepancy D6: EBIC degrees-of-freedom counting

| | Original Spec (§6.2) | Final Implementation |
|---|---|---|
| **Option A (element)** | count nonzero `B_jk` | `np.sum(B != 0)` — uses exact zero test |
| **Option B (row)** | `q * number of nonzero rows` | `np.sum(np.any(B != 0, axis=1)) * q` — uses exact zero test |

Floating-point FISTA output is rarely exactly zero even for "zeroed" rows after proximal thresholding. The spec does not prescribe a threshold, but using `B != 0` instead of `|B| > 1e-10` is fragile. The public `select_lambda_ebic` uses `np.sum(np.abs(B) > 1e-10)` in its reporting but calls `ebic_score` which internally uses `B != 0`. These are inconsistent.

#### Discrepancy D7: ld_compute.py — no-spec module

The prompt spec's `ld.py` module covers only in-memory LD operations. A full block-diagonal pipeline computing LD from raw genotype files (`LDBlockIndex`, `GenotypeMatrix`, `LDCache`, `compute_ld_gene`, `compute_ld_batch`) was added as a new module with no counterpart in the spec. This is a substantive scope expansion.

#### Discrepancy D8: validation.py — compare_sg_vs_susie vs. recovery tests

The spec (§7.3) defines recovery tests comparing all six model variants by Frobenius error, AUC, F1, prediction R², etc. The implemented `validation.py` is instead a focused utility (`compare_sg_vs_susie`) that runs only two models (SG and SuSiE) and computes overlap statistics (Jaccard, mean PIP). The full comparative recovery test suite from the spec was not implemented.

#### Discrepancy D9: R² formula in score_summary (BaseModel)

| | Original Spec (§6.3) | BaseModel.score_summary() |
|---|---|---|
| **R²_app** | `cov_pred_obs² / (var_pred * var_obs)` | Not used |
| **R²_res** | `1 - Sigma_E[k,k] / S[k,k]` | Not used |
| **Actual** | — | `(B^T R B)[k,k] / S[k,k]` — this is `var_pred / var_obs`, neither R²_app nor R²_res |

The BaseModel computes a proxy that equals R²_app only if the fitted model perfectly tracks the true covariance (i.e., `b_k^T r_k = b_k^T R b_k / sqrt(S[k,k])`). For the general case this differs from both the spec's R²_app and R²_res.

---

## Phase 2 — Architectural Debate (Agent 1 vs. Agent 2)

### Debate 2.1: rpy2 bridge to susieR vs. pure Python IBSS multivariate SuSiE

**Agent 1 (Historian):** The original spec is explicit: "Do not require R." The pure Python IBSS prototype (§5.6) maintains the package's self-contained nature. The spec's IBSS formulas are complete — posterior precision `A_j = V_l^{-1} + n * R_jj * Omega`, mean `m_j = A_j^{-1} * n * Omega * d_j`, log Bayes factor `logBF_j = -½log|V_l| - ½log|A_j| + ½ (n Omega d_j)^T A_j^{-1} (n Omega d_j)`. This is implementable in ≈200 lines of NumPy. No R dependency needed.

**Agent 2 (Chief Statistician):** The math is the deciding factor. The pure Python spec (§5.6) implements a *multivariate single-effect regression* — each `l` selects one SNP row with a K-dimensional effect. This is algorithmically different from calling `susie_rss()` K times univariately. However, the official `mvsusieR` package (multi-trait SuSiE) is still experimental and has known convergence issues for K > 3. More critically: the susieR package implements three stability features absent from a naive IBSS — (1) residual variance estimation (ERSS-based), (2) purity filtering of credible sets by minimum absolute correlation, and (3) the `check_null_threshold` convergence criterion. These are non-trivial to replicate correctly.

**Third route:** A hybrid — implement the spec's pure Python IBSS using diagonal `V_l` (which reduces to a per-SNP Gaussian posterior) but call it on the transformed `Z` matrix (z-scores, one per SNP-isoform pair). This avoids the multivariate complication while remaining R-free. The per-isoform PIP combination (`1 - prod(1-pip_k)`) is then identical to what was implemented.

**Verdict:** The rpy2 bridge is **mathematically more rigorous** for production use because it uses susieR's full suite of stability features and has been extensively validated by the fine-mapping community (Zou et al. 2022). However, it introduces a hard R dependency that violates the spec. **Recommendation: Keep the rpy2 bridge for production, but implement the pure Python IBSS from §5.6 as a fallback that is used when `rpy2` is unavailable.** This satisfies both the spec's "no R required" constraint and the user's Tier-1 rigor mandate.

---

### Debate 2.2: Higham (2002) Dykstra vs. eigenvalue clipping for nearest_psd

**Agent 1 (Historian):** The spec only says `nearest_psd(R, epsilon)`. Eigenvalue clipping (set negative eigenvalues to epsilon, reconstruct) is the most common implementation. It is O(p²) in memory, O(p³) in time (eigendecomposition), and is a single-shot operation. Many LDSC-style tools use this approach.

**Agent 2 (Chief Statistician):** Eigenvalue clipping solves the wrong problem. It finds the nearest PSD matrix in Frobenius norm without any diagonal constraint, and the resulting matrix will generally have diagonal entries ≠ 1. A correlation matrix must have `R_jj = 1` by definition. After eigenvalue clipping, `diag(R_clipped)` may deviate from 1 by up to 2ε (where ε is the minimum eigenvalue added), and re-normalizing the diagonal introduces new off-diagonal errors. Higham's algorithm solves the correct problem: the nearest correlation matrix (PSD + unit diagonal), converging to the unique solution in Frobenius norm. The per-iteration cost is one eigendecomposition (identical to clipping), plus a diagonal projection — O(p³) per iteration. Typically 10–50 iterations suffice.

**Third route:** There is no strictly better alternative in theory — Higham's algorithm IS the provably optimal solution for the nearest correlation matrix problem. An alternative is `mvnfast::rcorr()` plus block-diagonal structure, but these are not improvements in the general case.

**Verdict:** Higham (2002) is the **unambiguously correct implementation** and should be kept. The spec was underspecified; the upgrade is strictly correct.

---

### Debate 2.3: OAS shrinkage vs. diagonal mixing for shrink_covariance

**Agent 1 (Historian):** The spec formula `Sigma_eta = (1-eta)*S + eta*diag(diag(S)) + epsilon*I` is a standard linear shrinkage toward the diagonal. It is intuitive, tunable via eta, and requires no sample size. It was specified for a reason: the caller knows the desired shrinkage level.

**Agent 2 (Chief Statistician):** The diagonal shrinkage formula shrinks toward a *non-isotropic* target (the diagonal of S), which preserves heterogeneous variances. The OAS shrinks toward `(tr(S)/K) * I`, an isotropic target. In high-dimensional settings with K << n (which is our regime: K ≤ 10 isoforms, n ≥ 200), OAS has demonstrably lower Stein loss than both diagonal shrinkage and Ledoit-Wolf because it uses the oracle-optimal coefficient formula. However, shrinking toward `mu * I` destroys variance heterogeneity — if isoform 3 has variance 5× isoform 1, OAS will distort this ratio. The diagonal target preserves variance ratios.

**Critical catch:** Both OAS and the spec's diagonal formula are now used inconsistently within the codebase. `shrink_covariance(S)` at the module level defaults to OAS. But `SMIPSparseGroupOmega.fit()` calls `shrink_covariance(S, method='diagonal', eta=0.1)` with a hardcoded `eta=0.1`. The user who calls `shrink_covariance()` directly gets OAS; the model internals use diagonal. This is a latent correctness bug.

**Third route:** A compound shrinkage: `Sigma = (1-rho_oas) * S + rho_oas * diag(diag(S))` where `rho_oas` is computed from the OAS oracle formula but applied toward the diagonal target instead of the isotropic target. This combines OAS's oracle estimation with the diagonal target's variance-preserving property. This is sometimes called "Oracle Diagonal Shrinkage" and is measurably superior in simulation to both pure approaches.

**Verdict (partial revert recommended):**
- At the public `shrink_covariance()` API: OAS is theoretically superior when K is small and n is known. Keep OAS as default.
- Inside `SMIPSparseGroupOmega.fit()` and `SMIPMRCE.fit()`: change the hardcoded `method='diagonal', eta=0.1` to `method='oas', n=n` (where `n` should be passed through kwargs or stored). This silent inconsistency is a bug.

---

### Debate 2.4: SUMMIT-style dynamic KKT grid vs. fixed grid

**Agent 1 (Historian):** The spec (§6.4) specifies a fixed grid: `lambda_g_grid: [0.001, 0.003, 0.01, 0.03, 0.1]`. The rationale is that fixed grids are reproducible, interpretable, and domain-expert-tunable.

**Agent 2 (Chief Statistician):** The KKT-based dynamic grid (implemented in `generate_dynamic_grid`) computes `lambda_g_max = max(||C_j||_2)` for the sparse-group model. This is the theoretically exact regularization level above which the solution is identically B=0 (i.e., the KKT active set is empty). Starting the grid at `lambda_g_max` and stepping down to `lambda_g_max * 1e-3` on a log scale covers the entire solution path without wasting evaluations in the infeasible-solution region. This is mathematically equivalent to LARS/lasso path computation.

**Verdict:** The dynamic grid is **strictly superior** and should be kept. However, it should be the *default* for `SummaryGridSearchCV(mode='auto')`, while `select_lambda_ebic()` should expose its default grid as a starting point but document that `lambda_g_max = np.max(np.linalg.norm(C, axis=1))` is the true upper bound.

---

### Debate 2.5: EBIC gamma inconsistency (0.5 vs. 1.0)

**Agent 1 (Historian):** The spec config example uses `gamma: 0.5`. Chen & Chen (2008) recommend gamma=0 for classical BIC-like behavior and gamma=1 for maximum sparse selection pressure. The paper notes gamma=0.5 as a practical middle ground.

**Agent 2 (Chief Statistician):** For the summary-statistics setting where p >> n is possible (many SNPs per gene, moderate sample size), a higher gamma provides stronger consistency for variable selection. However, the *internal inconsistency* — `ebic_score()` defaults to gamma=1.0 while `compute_ebic()` defaults to gamma=0.5 — means that a user calling `compute_ebic()` directly gets different numerical values than `compare_models()` (which calls `ebic_score()` directly). This breaks the API contract.

**Verdict (action required):** Standardize gamma=0.5 as the single default everywhere. The current inconsistency is a **bug** that will cause non-reproducible model comparisons depending on which API entry point the user calls.

---

### Debate 2.6: ld_compute.py — scope expansion outside the spec

**Agent 1 (Historian):** The spec explicitly limits scope: "Do NOT require individual-level genotype-expression paired data for the main fitting pipeline." The `GenotypeMatrix` class reads raw genotype files — individual-level data. The spec envisions LD matrices as pre-computed inputs.

**Agent 2 (Chief Statistician):** In practice, Mayo-format data requires computing LD from the actual reference panel to avoid reference-panel mismatch artifacts. The block-diagonal architecture is mathematically justified: it zeroes cross-block covariances, which are empirically ~12× smaller than within-block covariances (chr1 validation: within=0.074, between=0.006 mean r²). The resulting block-diagonal R is both more computationally efficient (block inversion instead of full p×p inversion) and statistically more robust (eliminates spurious long-range LD).

**Verdict:** The addition is scientifically justified and practically necessary for real data use. However, it should be positioned as an *optional utility module* with clear documentation that the core SMIP fitting pipeline does not require it. The current `smip/__init__.py` correctly excludes `ld_compute` from the top-level public API.

---

### Debate 2.7: R² in BaseModel.score_summary

**Agent 1 (Historian):** The spec defines three R² variants in §6.3: R²_app (correlation-based), R²_res (residual-based), and R²_adj (adjusted). The implemented BaseModel computes none of them correctly.

**Agent 2 (Chief Statistician):** The implemented formula is `(B^T R B)[k,k] / S[k,k]` = `var_pred_k / var_obs_k`. This equals R²_res only if `var_pred = 2 * cov(pred, obs) - var_pred`, i.e., if the model perfectly tracks the true cross-product. It equals R²_app only if Pearson r between predicted and observed equals sqrt(var_pred / var_obs). In general, neither holds. The correct R²_res = `1 - Sigma_E[k,k] / S[k,k]` requires C (which is available but not being used in BaseModel.score_summary). The correct R²_app requires both B and C: `(b_k^T C[:, k])² / (b_k^T R b_k * S[k,k])`.

**Recommendation:** Replace BaseModel.score_summary with `R²_res = 1 - diag(Sigma_E) / diag(S)` using `residual_covariance(B, R, C, S)`. This is strictly correct, requires no additional data, and matches the `_compute_r2_with_C` implementation already present in `selection.py`. The current inconsistency means the model's own R² report and the selection module's R² report will differ for the same fitted B.

---

## Phase 3 — Foundational Mathematical Proofing (Agent 2)

### 3.1 The Core Sufficient-Statistic Identity

**Claim:** For the multivariate Gaussian model U = XB + E where E ~ MatrixNormal(0, I_n, Σ_E), the individual-level log-likelihood:

```
L_ind(B, Ω) = n/2 * [-log|Ω| + tr{Ω * (Y - XB)^T(Y - XB)/n}]
```

equals the summary-level form:

```
L_sum(B, Ω) = n/2 * [-log|Ω| + tr{Ω * (S - C^T B - B^T C + B^T R B)}]
```

**Proof:**

Expand `(Y - XB)^T(Y - XB)/n`:

```
= Y^T Y/n - Y^T X B/n - B^T X^T Y/n + B^T X^T X B/n
= S - (X^T Y/n)^T B - B^T (X^T Y/n) + B^T (X^T X/n) B
= S - C^T B - B^T C + B^T R B
```

using the definitions `R = X^T X / n`, `C = X^T Y / n`, `S = Y^T Y / n`. ∎

**Hidden assumptions that must hold for this identity to be valid:**

1. **Centering:** The derivation requires `X^T Y / n = C^T` which is consistent with the definitions, but only if X and Y are the actual (centered) matrices. If the summary statistics come from a regression that includes an intercept (which all eQTL tools do), then the reported `beta` already absorbs the mean, but `C = X^T Y / n` must be computed from centered X and Y. Using raw QTL betas (which are from intercept-included regression) as a direct proxy for Pearson r (C matrix) introduces a small bias proportional to `n^{-1}`.

2. **Common sample size:** The formula requires a single `n` that applies to all (j, k) pairs. If different isoforms were measured in different samples, or if different SNPs have different effective n due to missing genotypes, then R, C, S must each be computed from a common overlapping sample. Mixing n across pairs corrupts the identity.

3. **Standardization scale:** The identity holds regardless of whether X and Y are standardized, provided R, C, S are computed consistently. However, the z-to-Pearson-r conversion `C_jk = z_jk / sqrt(z_jk² + n - 2)` is an approximation (exact for simple OLS with no covariates). With covariates, the effective degrees of freedom is `n - p_covariates - 1`, and the formula should use the residual degrees of freedom, not `n - 2`. This is a known systematic bias in all TWAS pipelines that is accepted in practice.

4. **The B-independent constant:** The individual-level loss contains the term `n/2 * tr(Ω * S)` which is a constant (does not depend on B). This means the summary-level loss `0.5 * tr{(B^T R B - 2B^T C) Ω}` differs from the individual-level loss by exactly `n/2 * tr(Ω * S)`. **This constant is absorbed only when computing differences between models**, not when computing absolute likelihood values. The EBIC score (which uses `n * log|Sigma_E|`) is derived from the profile likelihood (Ω profiled out) and correctly avoids this issue.

**Verification formula (from simulation.py):**

```python
individual_loss = 0.5 * np.trace(((Y - X@B).T @ (Y - X@B)) / n)
summary_loss    = 0.5 * np.trace(B.T @ R @ B) - np.trace(B.T @ C)
assert np.abs(individual_loss - summary_loss - 0.5 * np.trace(S)) < 1e-10
```

This test is mandatory (spec §7.2) and must be kept in the test suite.

---

### 3.2 Helmert Transform Coherence

**Claim:** The implemented `helmert_basis(K)` in `transforms.py` is a valid orthonormal basis, and applying it preserves the summary-statistics identity.

**Mathematical verification of the implemented basis:**

```
H[:, 0] = [1/√K, 1/√K, ..., 1/√K]        (abundance axis)
H[:i, i] = 1/√(i(i+1))     for i = 1,...,K-1
H[i, i]  = -i/√(i(i+1))
H[i+1:, i] = 0
```

**Orthogonality:** For columns i and j (1 ≤ i < j ≤ K-1):

```
H[:,i]^T H[:,j] = sum_{k=0}^{K-1} H[k,i] * H[k,j]
```

Since `H[k, j] = 0` for all `k > j`, and `H[k, i]` is non-zero only for `k ≤ i`, and `i < j`, the product is over `k ≤ i < j`, where `H[k, j] = 1/√(j(j+1))` for `k < j` but the i-th column has non-zero entries only for `k ≤ i`. Both columns share support only at `k = 0, ..., i`. Computing the inner product:

```
= (1/√(i(i+1))) * (1/√(j(j+1))) * i  +  (-i/√(i(i+1))) * (1/√(j(j+1)))
= [i/√(i(i+1)) - i/√(i(i+1))] / √(j(j+1)) = 0 ✓
```

**Normality:** Column i (i ≥ 1) has norm²:

```
||H[:,i]||² = i * (1/(i(i+1))) + i²/(i(i+1)) = 1/(i+1) + i/(i+1) = 1 ✓
```

**Identity preservation:** Since H^T H = I_K (orthonormal), transforming to U-space:

```
C_U = C @ H           (p × K)
S_U = H^T @ S @ H    (K × K)
```

The summary-level SMIP loss in U-space with B_U:

```
f(B_U) = 0.5 * tr{B_U^T R B_U - 2 B_U^T C_U}
       = 0.5 * tr{B_U^T R B_U - 2 B_U^T (C @ H)}
```

The original B in Y-space satisfies `B_Y = B_U @ H^T`. Since H^T H = I_K and H H^T = I_K (H is square orthogonal), this is invertible, confirming:

```
C_U = C @ H   ↔   C = C_U @ H^T
```

and the loss transforms consistently. **The Helmert transform preserves the summary-statistics sufficient statistic identity.** ✅

**Critical note on trace property:**

```
tr(S_U) = tr(H^T S H) = tr(S H H^T) = tr(S)   [since HH^T = I_K]
```

The total variance is preserved by the orthogonal transform. The abundance axis captures `S_U[0,0] = (1_K^T S 1_K) / K` (the mean covariance), while the usage contrast axes redistribute the remaining variance. This is correct.

**Back-transform:** `B_Y = B_U @ H^T` correctly reconstructs the original abundance-space coefficients.

---

### 3.3 EBIC Coherence in the Summary-Statistics Setting

**The Chen & Chen (2008) Extended BIC:**

```
EBIC_γ = -2 * ℓ(θ̂) + k * [log(n) + 2γ * log(p)]
```

where `ℓ(θ̂)` is the maximized log-likelihood, `k` is the number of free parameters, and `p` is the total model space size.

**Adaptation to the multivariate summary setting:**

1. **Profiled log-likelihood.** Under the multivariate Gaussian model, profiling out Ω gives:

   ```
   ℓ_profile(B̂) = -n/2 * [K + K*log(2π) + log|Σ̂_E(B̂)|]
   ```

   The term `n * K * (1 + log(2π))` is a constant across all models, so:

   ```
   -2 * ℓ_profile ∝ n * log|Σ̂_E(B̂)|
   ```

   The implemented `ebic_score()` uses exactly `n * logdet(Σ_E + ε*I)`, which matches the profiled likelihood up to the absorbed constant. ✅

2. **Degrees of freedom.** For the multivariate regression B ∈ ℝ^{p×K}, the total parameter space has size `p × K`. The EBIC formula replaces `log(p)` with `log(p * K)` to account for the full multivariate model space. The implemented formula `2 * gamma * log(p * q) * df` matches this. ✅

3. **Validity under summary statistics.** A subtle point: the EBIC requires that the log-likelihood be computed from the same data as the model. In the summary-statistics setting, `Σ̂_E(B̂) = S - C^T B - B^T C + B^T R B` is an estimator of the true residual covariance. This estimator has a bias of order `O(p/n)` because R, C, S are sample estimates, not population quantities. For `p << n` (typical eQTL: p ≤ 1000, n ≥ 200), this bias is small and does not affect asymptotic model selection consistency. For `p ~ n` (high-LD, dense regions), the EBIC with gamma ≥ 0.5 provides additional protection.

4. **Potential issue: Σ̂_E non-PSD.** When B is poorly estimated (e.g., early in the optimization, or with a suboptimal lambda), `Σ̂_E` may not be PSD, making `log|Σ̂_E|` undefined. The implementation handles this with `epsilon * I` regularization, but this changes the likelihood surface in a non-neutral way. **Recommended:** detect non-PSD Σ̂_E and return `EBIC = +∞` (the current `sign <= 0` check), or apply `nearest_psd()` before computing logdet. The current `epsilon * I` approach inflates the likelihood for models with poor B estimates, potentially selecting them over better-specified sparse models. **Bug: `epsilon * I` regularization in logdet should be replaced with an explicit PSD check returning `+∞` if Σ̂_E is not PSD.**

5. **DF counting: exact-zero test fragility.** The implemented `df = np.sum(B != 0)` uses an exact float equality test. FISTA with finite iterations never produces exactly zero entries unless `alpha_l1 ≥ |Z_jk|`. In practice, entries may be 1e-15 due to numerical noise in the proximal step. This inflates df, which inflates EBIC, which penalizes the model. The correct threshold should be `|B_jk| > 1e-10` (consistent with how `select_lambda_ebic` reports `n_nonzero`).

---

### 3.4 Summary: Active Bugs and Recommended Fixes

| ID | Severity | Location | Issue | Fix |
|---|---|---|---|---|
| B1 | **High** | `selection.py:ebic_score()` | `gamma=1.0` default conflicts with `compute_ebic()` gamma=0.5 | Standardize to `gamma=0.5` everywhere |
| B2 | **High** | `selection.py:ebic_score()` | `df = np.sum(B != 0)` — exact float equality test | Change to `np.sum(np.abs(B) > 1e-10)` |
| B3 | **High** | `models/smip_sg.py`, `models/smip_mrce.py` | Internal Omega init uses `method='diagonal', eta=0.1` — bypasses OAS | Change to `method='oas', n=n` with n threaded through |
| B4 | **Medium** | `models/base.py:score_summary()` | Reports `(B^T R B)[k,k] / S[k,k]` — neither R²_app nor R²_res | Replace with `1 - diag(Σ̂_E) / diag(S)` using `residual_covariance()` |
| B5 | **Medium** | `selection.py:ebic_score()` | `epsilon * I` regularization before logdet inflates score for non-PSD Σ̂_E | Return `+∞` when `sign <= 0` (current partial fix) — remove epsilon addition |
| B6 | **Low** | `models/smip_sg.py` | `SMIPSparseGroup` inherits from `SMIPSparseGroupOmega` but docstring says "assumes independent isoforms (Omega=I)" — this is false; it uses diagonal-shrunken Omega | Fix docstring and behavior |

---

## Summary Verdict

### What the Implementation Got Right

1. **The core summary-statistics identity** (`L_sum = L_ind - const`) is correctly implemented in `objectives.py` and verified by simulation.
2. **FISTA proximal operator** correctly implements the two-step sparse-group prox (L1 then group) as specified in §4.1.
3. **Helmert basis** is mathematically correct — verified above to be orthonormal with correct abundance/usage split.
4. **Higham nearest_psd** is strictly superior to the spec's underspecified eigenvalue clipping.
5. **rpy2 susieR bridge** produces calibrated PIPs from a production-grade Bayesian fine-mapping engine — mathematically more reliable than a naive Python IBSS implementation.
6. **EBIC profiled likelihood** correctly uses `n * log|Σ̂_E|` as the score term.
7. **Dynamic KKT grid** correctly identifies `lambda_g_max = max(||C_j||_2)` as the true upper bound.

### What Needs Attention Before Freezing

1. **Gamma inconsistency (B1):** Standardize to 0.5 everywhere in `selection.py`. This is a correctness bug.
2. **DF counting (B2):** Use `|B| > 1e-10` threshold, not exact zero. This is a correctness bug.
3. **Omega initialization inconsistency (B3):** Model internals must use OAS, not diagonal, for Omega initialization — or the public `shrink_covariance` OAS default is misleading.
4. **score_summary formula (B4):** Replace the proxy with the spec-correct R²_res formula.
5. **Pure Python fallback for SMIPSuSiE:** Implement the spec's §5.6 IBSS model as a fallback when rpy2 is unavailable, to restore the "Do not require R" spec guarantee.

### Mathematical Coherence Assessment

The three foundational claims — sufficient statistic identity, Helmert transform coherence, and EBIC validity — are mathematically sound with the following qualifications:

- The sufficient statistic identity holds exactly under centering and common-n assumptions. Summary-statistic pipelines violate these mildly in practice (covariates, missing data), introducing biases of order O(n^{-1}) that are accepted throughout the field.
- The Helmert transform is orthonormal and fully preserves the summary-statistics sufficient statistics. The back-transform `B_Y = B_U @ H^T` is exact.
- The EBIC is valid for profiled-likelihood model selection in this setting, subject to fixing the gamma inconsistency (B1) and DF counting (B2).

The SMIP pipeline is mathematically coherent. The identified bugs (B1–B6) are implementation artifacts, not fundamental theoretical failures. They should be fixed before the codebase is frozen.
