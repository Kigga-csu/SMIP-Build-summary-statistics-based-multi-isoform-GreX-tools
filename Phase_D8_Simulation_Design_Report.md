# Phase D8 — Simulation Framework Design Report

**Purpose:** Design a high-quality `smip/simulation.py` for benchmarking SMIP against isoTWAS.
**Status:** Design only — no code written. Pending user approval before implementation.
**Author:** Claude Code (Sonnet 4.6) | Date: 2026-05-10

---

## 1. Executive Summary

The gemini code in `gemini_code/` constitutes a proof-of-concept that contains critical mathematical errors and missing infrastructure. These errors would produce invalid benchmarks if used as-is. This report:

1. Establishes the canonical isoTWAS Data Generating Process (DGP) from the authoritative R source
2. Catalogues every bug in the gemini code with mathematical justification
3. Proposes a clean API for `smip/simulation.py` that faithfully replicates the canonical DGP
4. Documents compatibility requirements with the refactored SMIP models (n threading, OAS, adj R²)

---

## 2. Canonical isoTWAS DGP (Ground Truth from R Source)

Source: `isotwas_manu_scripts/Simulations/SimulatePredictions_New.R` and `GeneNotIso_Function.R`.

### 2.1 Genotype Generation

The R scripts use `MOSTWAS::simGeno(seed_matrix, n)` which resamples `n` haplotypes from the empirical correlation structure of real PLINK `.bed` files (ukbiobank/Mayo LD reference). This is critical: the LD structure is **real**, not parametric.

For a synthetic simulator (Route 1/2), we must replace this with a parametric approximation. The strategy report specifies:
- Scenario A: AR(1), ρ = 0.8, block size = 10
- Scenario B: AR(1), ρ = 0.5, block size = 5  
- Scenario C: AR(1), ρ = 0.85, block size = 15
- Scenario D: AR(1), ρ = 0.6, block size = 5

**Key invariant from R code:** X is column-standardized (each SNP has mean=0, sd=1) before any downstream computation.

### 2.2 Canonical `simB` — Effect Size Model

From `SimulatePredictions_New.R` lines 16–49:

```
n_qtls = max(1, floor(p_c * p))           # total causal SNPs
which_shared = sample(p, floor(p_s * n_qtls))   # shared across ALL isoforms

For each isoform k = 1..K:
  c_qtls = sample(remaining, n_qtls - |which_shared|)   # isoform-specific
  causal_k = union(c_qtls, which_shared)
  B[causal_k, k] ~ N(0, sqrt(h² / n_qtls))             # effect prior
```

**Critical formula: `sd = sqrt(h² / n_qtls)`.**
This encodes heritability into the prior SD directly. When n_qtls causal SNPs each contribute independently, the total genetic variance is `n_qtls * (h²/n_qtls) = h²`. This is mathematically exact for standardized X.

### 2.3 Noise Model — Matrix Normal + Independent

From `SimulatePredictions_New.R` lines 61–89:

```
simulateCorr(d, low, high):
    mat = Uniform(low, high) matrix, d×d
    diag(mat) = 1
    V = mat %*% t(mat)          # tcrossprod — always PSD
    return round(V / max(V), 3) # normalize by scalar max

V = simulateCorr(K, -0.4, 0.4)     # isoform correlation (K×K)
W = simulateCorr(n, -0.02, 0.02)   # sample correlation (n×n)

U ~ MatrixNormal(0, σ_h·W, σ_h·V)  # correlated non-genetic noise
E ~ MVN(0, (1 - h² - σ_h)·I_n)    # independent noise, per isoform transposed

Y = X·B + U + E
```

**Note on `simulateCorr`:** The R code's normalization by `max(V)` produces a scaled-down PSD matrix. It is NOT a proper correlation matrix (diagonal entries ≠ 1 in general — only the densest row will have diagonal = 1 after normalization). The R code uses this matrix as the **covariance** argument to `rmatrixnorm`, not as a correlation matrix. The scaling is absorbed into the `σ_h` multiplier.

**Key noise decomposition:** `Var(Y) = Var(XB) + σ_h·V + (1-h²-σ_h)·I`
For standardized Y: `h²` = genetic fraction, `σ_h` = correlated non-genetic fraction, `1-h²-σ_h` = independent noise fraction. These three must sum to ≤ 1.

### 2.4 Sufficient Statistics Convention

From strategy report (explicit):
```
R = (1/(n-1)) · X^T X     (LD / SNP correlation matrix)
C = (1/(n-1)) · X^T Y     (SNP–isoform marginal association)
S = (1/(n-1)) · Y^T Y     (isoform phenotypic covariance)
```

`n` passed to `model.fit()` is `n_QTL` — the eQTL study sample size, not the LD panel size.

### 2.5 isoTWAS Parameter Space (from SimulatePredictions_New.R)

The R benchmark sweeps:
```
n_qtl  ∈ {200, 500, 1000}
p_c    ∈ {0.001, 0.01, 0.05, 0.1}
p_s    ∈ {0, 0.5, 1.0}
h²     ∈ {0.05, 0.10, 0.25}
σ_h    ∈ {0.10, 0.25}
K      ∈ {2, 5, 10}
chroms = 1:22 (real genotypes)
reps   = 10 per cell
```

---

## 3. Critical Bug Analysis — Gemini Code

### 3.1 `simulate_route3.py` — `Route3Simulator`

#### Bug R3-B1: Wrong Effect Scale (CRITICAL)

```python
# WRONG (line 54-55):
self.B_true[idx, :] = np.random.normal(0, 1, size=self.q)

# CORRECT:
n_qtls = max(1, int(np.floor(p_c * p)))
self.B_true[idx, :] = np.random.normal(0, np.sqrt(h2 / n_qtls), size=self.q)
```

Using N(0,1) makes effects ~1/sqrt(h²/n_qtls) times too large. For p=200, p_c=0.05, h²=0.5: correct SD = sqrt(0.5/10) ≈ 0.22. The N(0,1) is ~4.5× larger. The heritability of the simulated data will be far higher than intended and model comparisons will be meaningless.

#### Bug R3-B2: MOSTWAS Subprocess Dependency (BLOCKING)

`generate_base_genotype()` shells out to Rscript with `MOSTWAS::simGeno`. This will fail on any machine without R + MOSTWAS installed, cannot be parallelized, and produces no deterministic output from Python seeds alone. The new simulation framework must use a fully Python-native genotype model for Routes 1/2.

#### Bug R3-B3: No X Standardization Before Sufficient Stat Computation

The R code applies per-SNP standardization before computing sufficient statistics. Route 3's `_generate_phenotype_with_h2()` uses the raw `self.X_full` without ensuring it is standardized. The simulation must explicitly standardize X (mean=0, sd=1 per SNP) before computing R, C, S.

#### Bug R3-B4: Simplified Noise Model — Missing Correlated Noise Component

`_generate_phenotype_with_h2()` only implements independent Gaussian noise:
```python
noise = np.random.normal(0, 1, size=(self.n, self.q)) * np.sqrt(var_e)
```
The isoTWAS noise model requires **two components**: (1) the Matrix Normal correlated component `U` and (2) the independent component `E`. Without U, Scenarios A and D are correct but Scenarios B and C lack the correlated noise that is the whole point of those scenarios.

#### Bug R3-B5: Scenario D Effect Scale (CRITICAL)

```python
# WRONG (line 174):
self.B_true[causal_idx, k] = np.random.normal(0, 10)  # "Huge effect"
```

A fixed scale of 10 is arbitrary and disconnected from the heritability parameter. The correct construction should use `sd = sqrt(h²/1)` (one causal SNP) with appropriate LD. A huge arbitrary effect will make all models trivially succeed — this scenario loses its discriminative power.

---

### 3.2 `simulate_smip_vs_isotwas.py` — `simulate_data()` and `run_scenario()`

#### Bug S-B1: Non-existent Class `SMIPSuSiEInf` (BLOCKING)

```python
# Line 11 import + line 163:
from smip.models.susie_inf import SMIPSuSiEInf
'SuSiE-Inf': SMIPSuSiEInf(L=5, maxiter=50)
```

`smip/models/susie_inf.py` does not exist in the current codebase. The current SuSiE interface is `SMIPMSuSiE` in `smip/models/smip_mvsusie.py` (rpy2/susieR bridge). This will fail at import.

#### Bug S-B2: Invalid Correlation Matrix Construction (CRITICAL)

```python
# Lines 56-59:
V = np.random.uniform(-0.4, 0.4, (n_tx, n_tx))
np.fill_diagonal(V, 1.0)
V = V @ V.T                  # PSD, but diagonal entries ≠ 1
V = V / np.max(V)            # scalar normalization — diagonal entries still ≠ 1
```

After `V @ V.T`, entry `V[i,i] = sum(V[i,:]²)`. Since row i has `V[i,i]=1` and `n_tx-1` off-diagonal entries of magnitude ≤ 0.4, diagonal entries range roughly from 1 to `1 + (n_tx-1)*0.16`. After dividing by `max(V)`, the diagonal entries are NOT all 1. The result is a positive-semidefinite matrix but **not a correlation matrix**.

The R code `simulateCorr()` has the same structural issue — it also does not produce a proper correlation matrix. However in R it is used as the covariance argument to `rmatrixnorm` with scale `σ_h`, so the matrix's absolute diagonal values are not required to be 1. The Python code passes this matrix to `np.random.multivariate_normal(..., V, ...)` where V is treated as a covariance — which will work, but the result is **not replicating the R Model Normal semantics** (see Bug S-B3).

**Correct construction for a random positive-definite correlation matrix:**
```python
# Method: random matrix → PSD via A + A^T → normalize diagonals to 1
A = rng.uniform(-rho_scale, rho_scale, (K, K))
A = (A + A.T) / 2
M = A + K * np.eye(K)      # ensure PD
D = np.diag(1.0 / np.sqrt(np.diag(M)))
V = D @ M @ D              # proper correlation matrix, diag = 1 exactly
```

#### Bug S-B3: Missing Sample-Level Correlation W (Mathematical Error)

The R model uses:
```
U ~ MatrixNormal(0, σ_h·W, σ_h·V)
```

Where W is an n×n sample correlation matrix that models **cross-subject non-genetic correlation** (e.g., batch effects, population structure). The Python code completely omits W:

```python
# Python (lines 62-63):
U_train = np.random.multivariate_normal(np.zeros(n_tx), V, n_train) * np.sqrt(sigma_h)
```

`multivariate_normal(..., V, n_train)` draws `n_train` i.i.d. rows from MVN(0, V), treating subjects as independent. This replicates `MatrixNormal(0, I_n, V)`, not `MatrixNormal(0, W, V)`. When W ≠ I, the sample correlations create a systematic confound that MRCE is specifically designed to detect. Omitting W **removes the very signal that makes Scenario B a valid MRCE test case**.

#### Bug S-B4: Non-existent R Script (BLOCKING)

```python
# Line 88:
script_path = os.path.join(os.path.dirname(__file__), "tests", "run_isotwas_mrce.R")
```

No such script exists in `gemini_code/tests/` or anywhere in the project. The isoTWAS comparison baseline will silently return `np.zeros(...)` for every replicate.

#### Bug S-B5: B_true Inconsistency After Y Standardization

`simulate_data()` generates `B_true` with effects scaled to `h²` for the **unstandardized** Y. Then Y is standardized (lines 75–76):
```python
Y_train = (Y_train - Y_train.mean(axis=0)) / Y_train.std(axis=0, ddof=1)
```

After this, the theoretical heritability of the standardized Y explained by `X @ B_true` is no longer exactly `h²`. The returned `B_true` is inconsistent with the standardized targets. F1 and support recovery computed against this B_true are therefore biased.

**Fix:** Either do not standardize Y (and operate on the natural scale), or recompute `B_true` as the OLS solution on the standardized data, or document that `B_true` is used only for support recovery (non-zero pattern), not magnitude.

---

## 4. Proposed API Design for `smip/simulation.py`

### 4.1 Design Principles

1. **Faithful to canonical DGP** — simB mechanics and noise model match the R source exactly
2. **Three routes, clean separation** — Route 1 (synthetic AR(1)), Route 2 (block LD), Route 3 (real genotypes via bigsnpr/plink)
3. **No R/subprocess dependency** for Routes 1 and 2 — fully NumPy/SciPy
4. **Explicit `n` propagation** — every call to `model.fit()` passes `n=bundle.n`
5. **Return DataBundle** — one object contains R, C, S, B_true, n, and optionally X, Y for isoTWAS comparison
6. **Reproducible seeds** — all randomness controlled via `np.random.default_rng(seed)`

### 4.2 Core Data Structures

```python
@dataclass
class SimConfig:
    K: int = 5              # number of isoforms
    p: int = 500            # number of SNPs
    n: int = 500            # sample size (n_QTL)
    p_c: float = 0.01       # causal fraction
    p_s: float = 0.5        # shared fraction
    h2: float = 0.10        # heritability (genetic fraction)
    sigma_h: float = 0.10   # correlated non-genetic noise fraction
    rho: float = 0.6        # LD AR(1) parameter
    block_size: int = 5     # SNPs per LD block
    route: int = 1          # 1=AR(1), 2=block LD, 3=real geno
    seed: Optional[int] = None

@dataclass
class DataBundle:
    R: np.ndarray           # p×p LD matrix
    C: np.ndarray           # p×K marginal association matrix
    S: np.ndarray           # K×K phenotypic covariance
    B_true: np.ndarray      # p×K true effect matrix
    n: int                  # sample size (for model.fit(n=n))
    # Optional: retained for isoTWAS individual-level comparison
    X: Optional[np.ndarray] = None
    Y: Optional[np.ndarray] = None
    config: Optional[SimConfig] = None
```

### 4.3 Module-Level Functions

```python
# ── Genotype Generation ──────────────────────────────────────────────────────

def make_ld_ar1(p: int, rho: float, block_size: int, rng) -> np.ndarray:
    """
    Build p×p AR(1) LD correlation matrix with block structure.
    Within block: R[i,j] = rho^|i-j|
    Between blocks: R[i,j] = 0
    Returns PD symmetric matrix with diag = 1.
    """

def make_ld_block(p: int, rho_within: float, rho_between: float,
                  block_size: int, rng) -> np.ndarray:
    """
    Block-diagonal LD. Same AR(1) within blocks, constant rho_between
    across blocks. Suitable for Route 2.
    """

def sample_genotypes(R_ld: np.ndarray, n: int, rng) -> np.ndarray:
    """
    Draw n samples from N(0, R_ld), clamp to [-3,3], return n×p matrix.
    Ensures column-standardization (mean=0, std=1) exactly.
    """

# ── Effect Size Model ────────────────────────────────────────────────────────

def sim_b(p: int, p_c: float, p_s: float, h2: float, K: int,
          rng) -> np.ndarray:
    """
    Canonical simB from isoTWAS SimulatePredictions_New.R.
    
    n_qtls = max(1, floor(p_c * p))
    shared = sample(p, floor(p_s * n_qtls))   # same rows for all K
    For k in 1..K:
        specific_k = sample(remaining, n_qtls - |shared|)
        causal_k   = union(shared, specific_k)
        B[causal_k, k] ~ N(0, sqrt(h2 / n_qtls))
    
    Returns B: p×K np.ndarray
    """

# ── Correlation Matrix Construction ─────────────────────────────────────────

def make_correlation_matrix(d: int, rho_abs_max: float, rng) -> np.ndarray:
    """
    Generate a proper d×d random PD correlation matrix (diag = 1 exactly).
    
    Algorithm:
      A = Uniform(-rho_abs_max, rho_abs_max), d×d, symmetrized
      M = A + d * I      # ensure PD
      D = diag(1/sqrt(diag(M)))
      V = D @ M @ D      # normalize to correlation matrix
    
    Replaces simulateCorr() with a mathematically correct version.
    """

# ── Noise Model ──────────────────────────────────────────────────────────────

def sim_noise(n: int, K: int, V: np.ndarray, sigma_h: float,
              sigma_e2: float, rng,
              W: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Canonical two-component noise:
      U ~ MatrixNormal(0, sigma_h * W, sigma_h * V)
      E ~ MVN(0, sigma_e2 * I_K)  per subject
    
    If W is None, defaults to I_n (independent subjects — correct for
    Routes 1/2 where there is no cross-subject batch structure).
    
    For MatrixNormal(0, sigma_h*W, sigma_h*V):
      - Row covariance (n×n): sigma_h * W  → captures cross-subject noise correlation
      - Col covariance (K×K): sigma_h * V  → captures cross-isoform noise correlation
      - Sampling: U = chol(W) @ Z @ chol(V).T * sigma_h  where Z ~ N(0,I)
    
    Returns Y_noise: n×K
    """

# ── Sufficient Statistics ────────────────────────────────────────────────────

def compute_sufficient_stats(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    R = X^T X / (n-1)
    C = X^T Y / (n-1)
    S = Y^T Y / (n-1)
    
    Requires X, Y to already be column-standardized (mean=0, std with ddof=1).
    Returns (R, C, S).
    """

# ── Top-Level Data Generator ─────────────────────────────────────────────────

def generate_data(config: SimConfig) -> DataBundle:
    """
    Full DGP pipeline:
    1. Build LD matrix from config.rho, config.block_size (Route 1/2)
    2. Sample n×p genotype matrix X, column-standardize
    3. Call sim_b() for B_true
    4. Compute genetic component G = X @ B_true
    5. Build V = make_correlation_matrix(K), W = I_n
    6. sigma_e2 = max(0, 1 - h2 - sigma_h)  [assert >= 0 or warn]
    7. Call sim_noise() for Y_noise
    8. Y = G + Y_noise, column-standardize Y
    9. Compute R, C, S via compute_sufficient_stats()
    10. Return DataBundle(R, C, S, B_true, n, X, Y, config)
    """
```

### 4.4 Scenario Factory Functions

```python
def scenario_A(n: int = 500, K: int = 5, n_rep: int = 50,
               seed: int = 0) -> List[DataBundle]:
    """
    High-LD Shared Effects — targets SparseGroup.
    Config: rho=0.8, block_size=10, p_s=1.0, p_c=0.01, h2=0.10, sigma_h=0.0
    """

def scenario_B(n: int = 500, K: int = 5, n_rep: int = 50,
               sigma_h: float = 0.25, seed: int = 0) -> List[DataBundle]:
    """
    Correlated Expression Noise — targets MRCE.
    Config: rho=0.5, block_size=5, p_s=0.5, p_c=0.05, h2=0.10, sigma_h=sigma_h
    sigma_h ∈ {0.10, 0.25}
    """

def scenario_C(n: int = 500, K: int = 5, n_rep: int = 100,
               seed: int = 0) -> List[DataBundle]:
    """
    Low-h² Fine-mapping — targets MSuSiE.
    Config: rho=0.85, block_size=15, p_s=0.0, p_c=0.01, h2=0.05, sigma_h=0.10
    """

def scenario_D(K: int = 5, n_rep: int = 50,
               seed: int = 0) -> List[DataBundle]:
    """
    Sufficiency Sweep — all models × n × parameter grid.
    Grid: n ∈ {200, 500}, p_s ∈ {0, 0.5, 1.0}, p_c ∈ {0.01, 0.05},
          h2 ∈ {0.05, 0.10, 0.25}, sigma_h ∈ {0.10, 0.25}
    Config: rho=0.6, block_size=5
    """
```

### 4.5 BenchmarkRunner

```python
@dataclass
class ModelResult:
    model_name: str
    B_est: np.ndarray
    r2_per_trait: np.ndarray         # from model.score_summary()
    mean_r2: float
    mean_r2_adj: Optional[float]      # only when n is provided
    f1: float                         # support recovery vs B_true
    frobenius_err: float              # ||B_est - B_true||_F
    recon_rho: Optional[float]        # Pearson(Ŷ_SMIP, Ŷ_isoTWAS) if provided
    runtime_s: float

class BenchmarkRunner:
    def __init__(self, models: Dict[str, BaseModel]):
        """
        models: e.g. {
          'SparseGroup': SMIPSparseGroup(lambda_g=..., lambda_s=...),
          'MRCE': SMIPMRCE(...),
          'Univariate': SummaryUnivariateElasticNet(...),
        }
        """

    def run(self, bundle: DataBundle) -> List[ModelResult]:
        """
        For each model:
        1. model.fit(bundle.R, bundle.C, S=bundle.S, n=bundle.n)  ← n propagated
        2. score = model.score_summary(bundle.R, bundle.C, bundle.S, n=bundle.n)
        3. Compute F1, Frobenius
        4. If bundle.X is available: compute recon_rho vs isoTWAS baseline
        Returns list of ModelResult.
        """

    def summarise(self, results: List[ModelResult]) -> pd.DataFrame:
        """Aggregate across replicates, return tidy DataFrame."""
```

---

## 5. Critical Design Decisions

### 5.1 W Matrix (Sample Correlation)

**Decision recommended: W = I_n for Routes 1 and 2.**

The sample correlation matrix W is an n×n matrix modeling cross-subject non-genetic correlation (batch effects, population stratification). For synthetic simulations where subjects are drawn i.i.d., W = I_n is the correct assumption. Including a non-identity W would require realistic population structure modeling (principal components, etc.) which is out of scope for Routes 1/2. Route 3 (real genotypes) should consider including W.

### 5.2 Y Standardization Protocol

**Decision: standardize Y only for computing sufficient statistics; return raw Y as well.**

The R code does NOT standardize Y before isoTWAS fitting. However, for SMIP, standardized Y makes the scale of `h²`, `sigma_h`, and the EBIC log-likelihood comparable across genes/experiments. The recommended protocol:

1. Compute Y_raw = XB + noise (on natural scale)
2. Return Y_raw as `bundle.Y` (for isoTWAS comparison, which does its own scaling)
3. Standardize Y for computing R, C, S: `Y_std = (Y_raw - mean) / std(ddof=1)`
4. `B_true` is defined on the unstandardized scale; for F1/support recovery this does not matter (only the nonzero pattern). Document explicitly.

### 5.3 Route 3 Interface

Route 3 requires real genotype data. The interface should accept a `genotype_path` pointing to a PLINK `.bed`/`.bim`/`.fam` triple, use `pandas-plink` (pure Python) rather than a subprocess call to R. This eliminates the MOSTWAS dependency.

```python
def load_genotypes_plink(bed_prefix: str, standardize: bool = True) -> np.ndarray:
    """Load PLINK binary genotype, impute missing with column mean, standardize."""
```

### 5.4 `simulateCorr` Replacement

The R `simulateCorr()` is NOT a valid correlation matrix generator. The proposed `make_correlation_matrix()` above produces a proper correlation matrix (diagonal = 1 exactly, PD). This is more mathematically correct and will produce well-conditioned V matrices.

However: to precisely replicate the R code's behavior (e.g., for a direct numerical comparison), an optional `legacy=True` flag can reproduce the R algorithm. This should default to `False`.

---

## 6. Compatibility with Refactored SMIP Models

### 6.1 n Propagation

Every `model.fit()` call in the benchmark MUST pass `n=bundle.n`. This enables:
- OAS shrinkage for Omega initialization (no fallback warning)
- Correct `n_` storage in `self.n_` for `score_summary()`
- Proper df for adjusted R²

```python
# Correct (required):
model.fit(bundle.R, bundle.C, S=bundle.S, n=bundle.n)

# WRONG (triggers OAS fallback + disables adj R²):
model.fit(bundle.R, bundle.C, S=bundle.S)
```

### 6.2 `score_summary()` Integration

After fitting, use the refactored `score_summary()` directly:

```python
scores = model.score_summary(bundle.R, bundle.C, bundle.S, n=bundle.n)
# Returns: r2_per_trait, mean_r2, n_nonzero_snps
#          + r2_adj_per_trait, mean_r2_adj  (when n > 2)
```

This uses the correct `R²_res = 1 - diag(Σ_E)/diag(S)` formula, not Pearson r² on individual data.

### 6.3 EBIC-Based Model Selection

`SummaryGridSearchCV` and `select_lambda_ebic` already pass `n` through to `model.fit()` after the Phase D8 Polish fix. The BenchmarkRunner should use `SummaryGridSearchCV` for hyperparameter selection:

```python
from smip.selection import SummaryGridSearchCV
wrapped = SummaryGridSearchCV(SMIPSparseGroup(), mode='auto', n_points=15, gamma=0.5)
wrapped.fit(bundle.R, bundle.C, S=bundle.S, n=bundle.n)
B_est = wrapped.best_estimator_.B_
```

### 6.4 MSuSiE Compatibility

`SMIPMSuSiE` requires rpy2 + susieR. The BenchmarkRunner must gracefully skip this model when rpy2 is unavailable, rather than crashing:

```python
try:
    from smip.models.smip_mvsusie import SMIPMSuSiE
    SUSIE_AVAILABLE = True
except ImportError:
    SUSIE_AVAILABLE = False
```

---

## 7. Evaluation Metrics

Matching the strategy report's three-metric framework:

| Metric | Formula | Purpose |
|---|---|---|
| `r2_mean` | `mean(1 - diag(Σ_E) / diag(S))` | In-sample residual fit (from `score_summary`) |
| `r2_adj_mean` | `mean(1 - (1-R²)(n-1)/(n-2))` | Adjusted R² via isoTWAS formula |
| `f1` | `2·TP/(2·TP+FP+FN)` on B nonzero pattern | Support recovery vs B_true |
| `frobenius` | `‖B_est - B_true‖_F` | Effect size estimation accuracy |
| `recon_rho` | `cor(Ŷ_SMIP, Ŷ_isoTWAS)` | Equivalence to individual-level isoTWAS |
| `delta_pred` | `‖R²_SMIP − R²_isoTWAS‖` | Sufficiency test (Scenario D) |
| `cs_size`* | mean credible set size | MSuSiE only — fine-mapping precision |
| `cs_coverage`* | frac(CS ∋ true causal) | MSuSiE only — Bayesian calibration |

*MSuSiE-specific metrics require extracting PIP/CS from the susieR result object.

---

## 8. Implementation Checklist (Pre-Code Approval)

Before writing any code, confirm:

- [ ] **Route 3 dependency**: Use `pandas-plink` (pure Python) or maintain subprocess to R? If subprocess, a `.R` helper script is required.
- [ ] **W matrix**: Confirm W = I_n for Routes 1/2. If W ≠ I for any scenario, the full Matrix Normal sampling requires Cholesky of W (O(n³) — expensive for n=500).
- [ ] **isoTWAS baseline**: Should the BenchmarkRunner include an actual isoTWAS R call via rpy2, or only compute `recon_rho` after the fact from saved B estimates? The former requires a working R + isotwas installation.
- [ ] **Scenario D parameter grid**: The full grid (2×3×2×3×2 = 72 cells × 50 reps) is ~3,600 model fits per SMIP model. Confirm this is acceptable or reduce.
- [ ] **`make_correlation_matrix` method**: Confirm the symmetrize + diagonal-normalize approach is acceptable, vs the R `simulateCorr` legacy approach.

---

## 9. File Structure Proposed

```
smip/
├── simulation.py          # NEW — all DGP code, DataBundle, BenchmarkRunner
│   ├── SimConfig
│   ├── DataBundle
│   ├── make_ld_ar1()
│   ├── make_ld_block()
│   ├── sample_genotypes()
│   ├── sim_b()
│   ├── make_correlation_matrix()
│   ├── sim_noise()
│   ├── compute_sufficient_stats()
│   ├── generate_data()
│   ├── scenario_A/B/C/D()
│   ├── ModelResult
│   └── BenchmarkRunner
tests/
├── test_simulation.py     # NEW — unit tests for DGP components
scripts/
├── run_benchmark.py       # NEW — CLI entry point for full Scenario D sweep
```

The gemini files (`gemini_code/simulate_route3.py`, `simulate_smip_vs_isotwas.py`) should be archived or deleted after the new `smip/simulation.py` is implemented. They should not be merged or re-used given the scope of bugs documented above.
