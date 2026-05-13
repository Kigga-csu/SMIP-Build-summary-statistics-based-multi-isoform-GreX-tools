"""
smip/simulation.py — Unified SMIP simulation framework.

Canonical isoTWAS Data Generating Process
------------------------------------------
Exact Python port of SimulatePredictions_New.R / GeneNotIso_Function.R:

    Y = X @ B + U + E

    X   n × p, column-standardised (mean=0, ddof=1 std=1)
    B   simB — n_qtls = max(1, floor(p_c × p))
             B[causal, k] ~ N(0, sqrt(h2 / n_qtls))     ← heritability-scaled
    U   MatrixNormal(0, σ_h·I_n, σ_h·V),  V = K×K proper correlation matrix
        Fast path for Routes 1/2 (W ≈ I_n): each row U[i,:] ~ MVN(0, σ_h·V)
    E   N(0, σ_e²·I_K) per sample,  σ_e² = 1 − h² − σ_h

Sufficient statistics (n−1 denominator — matches R convention):
    R = X^T X / (n−1)   LD correlation matrix,  diag = 1 exactly
    C = X^T Y / (n−1)   marginal SNP–isoform associations
    S = Y^T Y / (n−1)   isoform expression covariance

Three genotype routes
---------------------
    Route 1 (default): AR(1) block LD — fully Python, no R dependency
    Route 2:           Block-diagonal LD with configurable within/between ρ
    Route 3:           Real genotypes via rpy2 + MOSTWAS::simGeno

Backward compatibility
-----------------------
    simulate_gene_data() (the original API) is preserved unchanged at the
    bottom of this file. New code should use generate_data(SimConfig).
"""

from __future__ import annotations

import dataclasses
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# § 1  INTERNAL DGP HELPERS
# ══════════════════════════════════════════════════════════════════════════════

# ── Genotype generation ───────────────────────────────────────────────────────

def _ar1_block_genotypes(
    n: int,
    p: int,
    rho: float,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Standardised n × p genotype matrix with AR(1) block LD.

    Within each block of `block_size` SNPs:
        X[:, j] = ρ · X[:, j-1] + √(1 − ρ²) · ε_j
    Blocks are mutually independent. All columns standardised to
    mean = 0, ddof=1 std = 1 after generation.
    """
    X = np.zeros((n, p))
    n_blocks = int(np.ceil(p / block_size))
    for b in range(n_blocks):
        start = b * block_size
        end = min(start + block_size, p)
        X[:, start] = rng.standard_normal(n)
        for j in range(start + 1, end):
            X[:, j] = (
                rho * X[:, j - 1]
                + np.sqrt(max(1.0 - rho ** 2, 0.0)) * rng.standard_normal(n)
            )
    mu = X.mean(axis=0)
    std = X.std(axis=0, ddof=1)
    std = np.where(std < 1e-10, 1.0, std)
    return (X - mu) / std


def _block_diagonal_genotypes(
    n: int,
    p: int,
    rho_within: float,
    rho_between: float,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Block-diagonal LD genotypes (Route 2).

    Within each block: AR(1) with `rho_within`.
    Across blocks: shared common factor with loading √rho_between.

    Covariance structure (before standardisation):
        Cov(X_i, X_j) ≈ rho_within^|i−j| + rho_between  (same block)
        Cov(X_i, X_j) ≈ rho_between                       (different block)
    """
    X_blocks = _ar1_block_genotypes(n, p, rho_within, block_size, rng)

    if rho_between > 0.0:
        common = rng.standard_normal(n)
        X_blocks = (
            np.sqrt(1.0 - rho_between) * X_blocks
            + np.sqrt(rho_between) * common[:, np.newaxis]
        )

    mu = X_blocks.mean(axis=0)
    std = X_blocks.std(axis=0, ddof=1)
    std = np.where(std < 1e-10, 1.0, std)
    return (X_blocks - mu) / std


# ── Correlation matrix construction ──────────────────────────────────────────

def _make_correlation_matrix(
    d: int,
    rho_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a proper d × d random PD correlation matrix (diag = 1 exactly).

    Algorithm:
      1. A = Uniform(−rho_scale, rho_scale), d×d, zero diagonal, symmetrised
      2. M = I + A   (diagonal = 1 by construction)
      3. If min eigenvalue < 1e-6, shift M ← M + (1e-6 − λ_min)·I
      4. Normalize: V = D @ M @ D, D = diag(1/√diag(M))
         → diag(V) = 1 exactly, all eigenvalues > 0

    Replaces the legacy simulateCorr() which produced PSD but not proper
    correlation matrices (off-diagonal normalisation was scalar, not per-pair).
    """
    A = rng.uniform(-rho_scale, rho_scale, (d, d))
    A = (A + A.T) / 2.0          # symmetrize off-diagonals
    np.fill_diagonal(A, 0.0)     # zero diagonal before adding I

    M = np.eye(d) + A

    min_eig = float(np.linalg.eigvalsh(M).min())
    if min_eig < 1e-6:
        M += (1e-6 - min_eig) * np.eye(d)

    d_inv = 1.0 / np.sqrt(np.diag(M))
    V = (d_inv[:, None] * M) * d_inv[None, :]   # D @ M @ D without alloc
    np.fill_diagonal(V, 1.0)                     # enforce exact unit diagonal
    return V


def _simulate_corr(
    dim: int,
    low: float,
    high: float,
    rng: np.random.Generator,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Legacy isoTWAS simulateCorr() — kept for backward compatibility only.

    Uses tcrossprod normalisation that does NOT produce a proper correlation
    matrix (diagonal ≠ 1 in general). New code should use
    _make_correlation_matrix() instead.
    """
    mat = rng.uniform(low, high, (dim, dim))
    np.fill_diagonal(mat, 1.0)
    tmt = mat @ mat.T
    max_val = tmt.max()
    out = np.round(tmt / max_val, 3) if max_val > 0 else np.eye(dim)
    out += epsilon * np.eye(dim)
    return out


# ── Noise components ──────────────────────────────────────────────────────────

def _sample_U_canonical(
    n: int,
    K: int,
    sigma_h: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample correlated non-genetic noise via the canonical DGP.

    U ~ MatrixNormal(0, σ_h·I_n, σ_h·V)  with W = I_n (Routes 1 & 2).
    Equivalent to: each row U[i,:] ~ MVN(0, σ_h·V) independently.

    V is generated by _make_correlation_matrix → proper correlation matrix
    (diagonal = 1 exactly, PD).

    Returns
    -------
    U : n × K noise matrix
    V : K × K isoform correlation matrix (unit diagonal)
    """
    V = _make_correlation_matrix(K, rho_scale=0.4, rng=rng)
    Sigma_U = sigma_h * V
    try:
        L = np.linalg.cholesky(Sigma_U)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(Sigma_U), 0.0)))
    Z = rng.standard_normal((n, K))
    U = Z @ L.T
    return U, V


def _sample_matrix_normal_U(
    n: int,
    K: int,
    sigma_h: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Legacy noise sampler — uses simulateCorr() for backward compat.
    New code should use _sample_U_canonical().
    """
    V = _simulate_corr(K, -0.4, 0.4, rng)
    Sigma_U = sigma_h * V
    try:
        L = np.linalg.cholesky(Sigma_U)
    except np.linalg.LinAlgError:
        L = np.diag(np.sqrt(np.maximum(np.diag(Sigma_U), 0.0)))
    Z = rng.standard_normal((n, K))
    U = Z @ L.T
    return U, V


# ── Effect size model ─────────────────────────────────────────────────────────

def _simB_isotwas(
    p: int,
    K: int,
    p_causal: float,
    p_shared: float,
    h2: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Exact Python port of isoTWAS simB() from SimulatePredictions_New.R.

    n_qtls = max(1, floor(p_c × p))
    Shared SNPs  ~ sample(p, floor(p_s × n_qtls))  [same rows for all K]
    Per isoform k:
        specific_k = sample(complement, n_qtls − |shared|)
        B[specific_k ∪ shared, k] ~ N(0, √(h2 / n_qtls))

    Expected genetic variance per isoform = h2 when X is standardized.
    """
    B = np.zeros((p, K))
    n_qtls = max(1, int(np.floor(p_causal * p)))
    n_shared = int(np.floor(p_shared * n_qtls))
    effect_sd = np.sqrt(h2 / n_qtls)

    which_shared: np.ndarray = (
        rng.choice(p, n_shared, replace=False)
        if n_shared > 0
        else np.empty(0, dtype=int)
    )
    complement = np.setdiff1d(np.arange(p), which_shared)
    n_specific = n_qtls - n_shared

    for k in range(K):
        if n_specific > 0 and len(complement) >= n_specific:
            c_qtls = rng.choice(complement, n_specific, replace=False)
        else:
            c_qtls = complement[:n_specific]
        causal_idx = np.concatenate([c_qtls, which_shared]).astype(int)
        if len(causal_idx) > 0:
            B[causal_idx, k] = rng.normal(0.0, effect_sd, len(causal_idx))

    return B


def _polygenic_B(
    p: int,
    K: int,
    h2_polygenic: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Dense polygenic background: every entry ~ N(0, √(h2_poly / p)).
    Expected genetic variance per isoform = h2_polygenic.
    """
    return rng.normal(0.0, np.sqrt(h2_polygenic / p), (p, K))


# ── Sufficient statistics ─────────────────────────────────────────────────────

def _compute_sufficient_stats(
    X: np.ndarray,
    Y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute SMIP sufficient statistics using the (n−1) denominator.

    Requires X to be column-standardised with ddof=1. Then:
        R = X^T X / (n−1)   → proper correlation matrix (diag = 1 exactly)
        C = X^T Y / (n−1)
        S = Y^T Y / (n−1)
    """
    denom = X.shape[0] - 1
    R = X.T @ X / denom
    C = X.T @ Y / denom
    S = Y.T @ Y / denom
    return R, C, S


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _compute_f1(
    B_true: np.ndarray,
    B_est: np.ndarray,
    tol: float = 1e-5,
) -> float:
    """Element-wise support-recovery F1 score."""
    true_nz = np.abs(B_true) > tol
    est_nz = np.abs(B_est) > tol
    tp = int(np.sum(true_nz & est_nz))
    fp = int(np.sum(~true_nz & est_nz))
    fn = int(np.sum(true_nz & ~est_nz))
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2.0 * precision * recall / (precision + recall)


def _compute_frobenius(B_true: np.ndarray, B_est: np.ndarray) -> float:
    """Relative Frobenius error ‖B_est − B_true‖_F / ‖B_true‖_F."""
    denom = float(np.linalg.norm(B_true))
    if denom < 1e-10:
        return float(np.linalg.norm(B_est))
    return float(np.linalg.norm(B_est - B_true) / denom)


# ══════════════════════════════════════════════════════════════════════════════
# § 2  DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclasses.dataclass
class SimConfig:
    """
    Full specification of a simulation run.

    Fields
    ------
    K            : number of isoforms
    p            : number of SNPs
    n            : sample size (n_QTL — threaded into model.fit())
    p_c          : causal fraction of SNPs per isoform
    p_s          : fraction of causal SNPs shared across ALL isoforms
    h2           : per-isoform heritability from sparse causal SNPs
    sigma_h      : variance of correlated non-genetic noise U
    h2_polygenic : variance from dense polygenic background (Scenario E)
    rho          : AR(1) within-block correlation (Routes 1 & 2)
    rho_between  : between-block correlation (Route 2 only)
    block_size   : SNPs per LD block
    route        : 1=AR(1), 2=block-diagonal, 3=real genotypes (rpy2)
    seed         : RNG seed for reproducibility
    seed_matrix  : Route 3 only — n_ref × p reference genotype matrix

    Constraint: h2 + sigma_h + h2_polygenic ≤ 1
    """
    K: int = 5
    p: int = 500
    n: int = 500
    p_c: float = 0.01
    p_s: float = 0.5
    h2: float = 0.10
    sigma_h: float = 0.0
    h2_polygenic: float = 0.0
    rho: float = 0.6
    rho_between: float = 0.0
    block_size: int = 5
    route: int = 1
    seed: Optional[int] = None
    seed_matrix: Optional[np.ndarray] = dataclasses.field(
        default=None, repr=False
    )

    def __post_init__(self) -> None:
        total = self.h2 + self.sigma_h + self.h2_polygenic
        if total > 1.0 + 1e-8:
            raise ValueError(
                f"h2 + sigma_h + h2_polygenic = {total:.4f} > 1.0. "
                "No variance left for independent noise E."
            )


@dataclasses.dataclass
class DataBundle:
    """
    Output of generate_data(config).

    R, C, S are on the (n−1) denominator scale.
    B_true and B_sparse are on the standardised-Y scale.
    n is the sample size to thread into model.fit(n=bundle.n).
    """
    R:        np.ndarray         # p × p  LD correlation matrix
    C:        np.ndarray         # p × K  marginal SNP–isoform associations
    S:        np.ndarray         # K × K  isoform expression covariance
    B_true:   np.ndarray         # p × K  full effects (standardised-Y scale)
    B_sparse: np.ndarray         # p × K  sparse component only (for F1/support)
    n:        int                # sample size → model.fit(n=bundle.n)
    X:        Optional[np.ndarray] = dataclasses.field(default=None, repr=False)
    Y:        Optional[np.ndarray] = dataclasses.field(default=None, repr=False)
    config:   Optional[SimConfig]  = dataclasses.field(default=None, repr=False)


@dataclasses.dataclass
class ModelResult:
    """
    Per-model metrics returned by BenchmarkRunner.run().
    """
    model_name:   str
    B_est:        np.ndarray
    r2_per_trait: np.ndarray
    mean_r2:      float
    mean_r2_adj:  Optional[float]   # None when model.score_summary returns no adj
    f1:           float             # element-wise F1 vs B_sparse
    frobenius:    float             # relative Frobenius vs B_true
    runtime_s:    float


# ══════════════════════════════════════════════════════════════════════════════
# § 3  CORE DGP: generate_data
# ══════════════════════════════════════════════════════════════════════════════

def generate_data(config: SimConfig) -> DataBundle:
    """
    Full isoTWAS-canonical DGP pipeline → DataBundle.

    Steps
    -----
    1. Build genotype matrix X (standardised, ddof=1) via chosen route.
    2. sim_B: canonical simB with heritability-scaled effect sizes.
    3. Polygenic background: if h2_polygenic > 0, add dense B_poly.
    4. Canonical two-component noise: U (correlated) + E (independent).
    5. Assemble Y_raw = X @ B_total + U + E.
    6. Standardise Y_raw column-wise (ddof=1) → Y.
    7. Rescale B_true and B_sparse to the standardised-Y scale.
    8. Compute R, C, S with (n−1) denominator → diag(R) = 1 exactly.
    9. Return DataBundle (includes X, Y for optional isoTWAS comparison).
    """
    sigma_e2 = max(0.0, 1.0 - config.h2 - config.sigma_h - config.h2_polygenic)

    rng = np.random.default_rng(config.seed)
    n, p, K = config.n, config.p, config.K

    # ── Step 1: genotype matrix ───────────────────────────────────────────────
    if config.route == 3:
        from smip.sim_genotype import route3_genotypes
        if config.seed_matrix is None:
            raise ValueError(
                "SimConfig.seed_matrix must be set for route=3. "
                "Use load_plink_bed() or pass a pre-loaded n_ref × p array."
            )
        X = route3_genotypes(config.seed_matrix, n, rng)
    elif config.route == 2:
        X = _block_diagonal_genotypes(
            n, p, config.rho, config.rho_between, config.block_size, rng
        )
    else:
        X = _ar1_block_genotypes(n, p, config.rho, config.block_size, rng)

    # ── Step 2: sparse effect matrix (canonical simB) ─────────────────────────
    B_sparse = _simB_isotwas(p, K, config.p_c, config.p_s, config.h2, rng)

    # ── Step 3: polygenic background ─────────────────────────────────────────
    if config.h2_polygenic > 0.0:
        B_poly = _polygenic_B(p, K, config.h2_polygenic, rng)
        B_total = B_sparse + B_poly
    else:
        B_total = B_sparse.copy()

    # ── Step 4: two-component noise ───────────────────────────────────────────
    if config.sigma_h > 0.0:
        U, _V = _sample_U_canonical(n, K, config.sigma_h, rng)
    else:
        U = np.zeros((n, K))

    E = (rng.standard_normal((n, K)) * np.sqrt(sigma_e2)
         if sigma_e2 > 0.0 else np.zeros((n, K)))

    # ── Step 5: raw phenotype ─────────────────────────────────────────────────
    Y_raw = X @ B_total + U + E

    # ── Step 6: standardise Y ─────────────────────────────────────────────────
    Y_mu  = Y_raw.mean(axis=0)
    Y_std = Y_raw.std(axis=0, ddof=1)
    Y_std = np.where(Y_std < 1e-10, 1.0, Y_std)
    Y     = (Y_raw - Y_mu) / Y_std

    # ── Step 7: rescale B to standardised-Y scale ─────────────────────────────
    B_true_std   = B_total  / Y_std[np.newaxis, :]
    B_sparse_std = B_sparse / Y_std[np.newaxis, :]

    # ── Step 8: sufficient statistics (n−1 denominator) ──────────────────────
    R, C, S = _compute_sufficient_stats(X, Y)

    return DataBundle(
        R=R, C=C, S=S,
        B_true=B_true_std,
        B_sparse=B_sparse_std,
        n=n,
        X=X, Y=Y,
        config=config,
    )


# ══════════════════════════════════════════════════════════════════════════════
# § 4  SCENARIO FACTORIES
# ══════════════════════════════════════════════════════════════════════════════

def scenario_A(
    n: int = 500,
    K: int = 5,
    n_rep: int = 50,
    base_seed: int = 0,
) -> List[DataBundle]:
    """
    Scenario A — High-LD Shared Effects (targets SparseGroup).

    Strong AR(1) LD (ρ=0.8, block=10), fully shared effects (p_s=1.0),
    sparse causal architecture (p_c=0.01), no correlated noise.
    Expected winner: SMIP-SparseGroup over Univariate EN on F1 and Frobenius.

    Parameters
    ----------
    n       : sample size (200 or 500 per strategy report)
    K       : number of isoforms
    n_rep   : number of independent replicates
    base_seed : seed for rep i = base_seed + i
    """
    cfg = SimConfig(
        K=K, p=500, n=n,
        p_c=0.01, p_s=1.0,
        h2=0.10, sigma_h=0.0,
        rho=0.8, block_size=10,
        route=1,
    )
    return [
        generate_data(dataclasses.replace(cfg, seed=base_seed + i))
        for i in range(n_rep)
    ]


def scenario_B(
    n: int = 500,
    K: int = 5,
    n_rep: int = 50,
    sigma_h: float = 0.25,
    base_seed: int = 100,
) -> List[DataBundle]:
    """
    Scenario B — Correlated Expression Noise (targets MRCE).

    Moderate LD (ρ=0.5, block=5), partial sharing (p_s=0.5), moderate sparsity
    (p_c=0.05). Two noise levels: sigma_h ∈ {0.10, 0.25}. MRCE's explicit Ω
    estimation is predicted to win at sigma_h=0.25.

    Parameters
    ----------
    sigma_h : correlated noise fraction (0.10 or 0.25 per strategy report)
    """
    cfg = SimConfig(
        K=K, p=500, n=n,
        p_c=0.05, p_s=0.5,
        h2=0.10, sigma_h=sigma_h,
        rho=0.5, block_size=5,
        route=1,
    )
    return [
        generate_data(dataclasses.replace(cfg, seed=base_seed + i))
        for i in range(n_rep)
    ]


def scenario_C(
    n: int = 500,
    K: int = 5,
    n_rep: int = 100,
    base_seed: int = 200,
) -> List[DataBundle]:
    """
    Scenario C — Low-h² Fine-mapping (targets MSuSiE).

    Very strong LD (ρ=0.85, block=15), isoform-specific effects (p_s=0),
    very sparse (p_c=0.01), low heritability (h2=0.05). Hardest scenario:
    frequentist methods cannot distinguish causal from LD proxies.
    MSuSiE credible sets should localise correctly despite high LD.
    """
    cfg = SimConfig(
        K=K, p=500, n=n,
        p_c=0.01, p_s=0.0,
        h2=0.05, sigma_h=0.10,
        rho=0.85, block_size=15,
        route=1,
    )
    return [
        generate_data(dataclasses.replace(cfg, seed=base_seed + i))
        for i in range(n_rep)
    ]


def scenario_D_configs(
    K: int = 5,
    dev_mode: bool = False,
) -> List[SimConfig]:
    """
    Scenario D — Sufficiency Sweep parameter grid (returns configs, not data).

    dev_mode=True: 2 configs × 2 reps recommended — verifies pipeline execution
                   (~4 bundles total per model, ~20-50 fits across all models).
    dev_mode=False: 72 configs × 50 reps — full paper-quality HPC grid.

    Typical usage::

        configs = scenario_D_configs(dev_mode=True)
        n_rep   = 2 if dev_mode else 50
        results = []
        for cfg in configs:
            for rep in range(n_rep):
                bundle = generate_data(dataclasses.replace(cfg, seed=rep))
                results.extend(runner.run(bundle))

    Full grid (dev_mode=False):
        n      ∈ {200, 500}
        p_s    ∈ {0.0, 0.5, 1.0}
        p_c    ∈ {0.01, 0.05}
        h2     ∈ {0.05, 0.10, 0.25}
        sigma_h ∈ {0.10, 0.25}
        → 2 × 3 × 2 × 3 × 2 = 72 configurations
    """
    if dev_mode:
        n_vals   = [500]
        ps_vals  = [0.0, 1.0]
        pc_vals  = [0.01]
        h2_vals  = [0.10]
        sh_vals  = [0.10]
    else:
        n_vals   = [200, 500]
        ps_vals  = [0.0, 0.5, 1.0]
        pc_vals  = [0.01, 0.05]
        h2_vals  = [0.05, 0.10, 0.25]
        sh_vals  = [0.10, 0.25]

    configs = []
    for n in n_vals:
        for ps in ps_vals:
            for pc in pc_vals:
                for h2 in h2_vals:
                    for sh in sh_vals:
                        configs.append(SimConfig(
                            K=K, p=500, n=n,
                            p_c=pc, p_s=ps,
                            h2=h2, sigma_h=sh,
                            rho=0.6, block_size=5,
                            route=1,
                        ))
    return configs


# ══════════════════════════════════════════════════════════════════════════════
# § 5  BENCHMARK RUNNER
# ══════════════════════════════════════════════════════════════════════════════

class BenchmarkRunner:
    """
    Run a dict of SMIP models against a DataBundle and collect metrics.

    Model interface
    ---------------
    Every model must implement the BaseModel API:
        model.fit(R, C, S=S, n=n)
        model.B_                         (p × K, after fitting)
        model.score_summary(R, C, S, n)  (returns dict with r2_per_trait, ...)

    SummaryGridSearchCV wrappers are supported: after .fit(), the runner
    reads B_est from model.best_estimator_.B_ and calls score_summary on
    model.best_estimator_.

    Metrics returned per model per bundle
    ----------------------------------------
    r2_per_trait  : 1 − diag(Σ_E) / diag(S)  (from score_summary, correct)
    mean_r2       : mean over isoforms
    mean_r2_adj   : isoTWAS adjusted R² (when n is available)
    f1            : element-wise F1 vs bundle.B_sparse  (sparse support recovery)
    frobenius     : ‖B_est − B_true‖_F / ‖B_true‖_F
    runtime_s     : wall-clock seconds for model.fit()

    Parameters
    ----------
    models : dict mapping name → model instance (or SummaryGridSearchCV)
    verbose : print per-model progress if True
    """

    def __init__(
        self,
        models: Dict[str, object],
        verbose: bool = False,
    ) -> None:
        self.models  = models
        self.verbose = verbose

    def run(self, bundle: DataBundle) -> List[ModelResult]:
        """
        Fit all models on bundle and return a list of ModelResult.

        All model.fit() calls pass n=bundle.n — required for OAS shrinkage
        and adjusted R² computation in the refactored models.
        """
        results: List[ModelResult] = []

        for name, model in self.models.items():
            if self.verbose:
                print(f"  [{name}] fitting …", end=" ", flush=True)

            t0 = time.perf_counter()
            try:
                model.fit(bundle.R, bundle.C, S=bundle.S, n=bundle.n)
            except Exception as exc:
                warnings.warn(
                    f"BenchmarkRunner: {name}.fit() raised {type(exc).__name__}: {exc}",
                    RuntimeWarning, stacklevel=2,
                )
                dt = time.perf_counter() - t0
                results.append(ModelResult(
                    model_name=name, B_est=np.zeros_like(bundle.B_true),
                    r2_per_trait=np.zeros(bundle.B_true.shape[1]),
                    mean_r2=0.0, mean_r2_adj=None,
                    f1=0.0, frobenius=1.0, runtime_s=dt,
                ))
                if self.verbose:
                    print(f"FAILED ({exc})")
                continue

            dt = time.perf_counter() - t0

            # Resolve actual fitted model (handles SummaryGridSearchCV wrapper)
            fitted = (
                model.best_estimator_
                if hasattr(model, "best_estimator_")
                else model
            )
            B_est = np.array(fitted.B_)

            # Scores from refactored score_summary (uses correct R²_res formula)
            try:
                scores = fitted.score_summary(
                    bundle.R, bundle.C, bundle.S, n=bundle.n
                )
                r2_per = scores["r2_per_trait"]
                mean_r2 = float(scores["mean_r2"])
                mean_r2_adj = scores.get("mean_r2_adj", None)
            except Exception as exc:
                warnings.warn(
                    f"BenchmarkRunner: {name}.score_summary() failed: {exc}",
                    RuntimeWarning, stacklevel=2,
                )
                r2_per = np.zeros(bundle.B_true.shape[1])
                mean_r2 = 0.0
                mean_r2_adj = None

            f1 = _compute_f1(bundle.B_sparse, B_est)
            frob = _compute_frobenius(bundle.B_true, B_est)

            if self.verbose:
                print(f"R²={mean_r2:.3f}  F1={f1:.3f}  {dt:.1f}s")

            results.append(ModelResult(
                model_name=name, B_est=B_est,
                r2_per_trait=r2_per,
                mean_r2=mean_r2, mean_r2_adj=mean_r2_adj,
                f1=f1, frobenius=frob, runtime_s=dt,
            ))

        return results

    def summarise(self, results: List[ModelResult]) -> "pd.DataFrame":
        """
        Convert a flat list of ModelResult into a tidy pandas DataFrame.

        Typically used after accumulating results across replicates::

            all_results = []
            for bundle in bundles:
                all_results.extend(runner.run(bundle))
            df = runner.summarise(all_results)
        """
        import pandas as pd

        rows = []
        for r in results:
            rows.append({
                "model":       r.model_name,
                "mean_r2":     r.mean_r2,
                "mean_r2_adj": r.mean_r2_adj,
                "f1":          r.f1,
                "frobenius":   r.frobenius,
                "runtime_s":   r.runtime_s,
            })
        return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# § 6  BACKWARD-COMPATIBLE PUBLIC API  (unchanged from original implementation)
# ══════════════════════════════════════════════════════════════════════════════

def simulate_gene_data(
    n: int,
    p: int,
    K: int,
    architecture: str,
    h2: float,
    p_causal: float,
    p_shared: float = 1.0,
    residual_corr: float = 0.0,
    sigma_h: float | None = None,
    ld_structure: str = "identity",
    ld_rho: float | None = None,
    ld_block_size: int = 5,
    h2_polygenic: float = 0.0,
    seed: int | None = None,
) -> dict:
    """
    Simulate multivariate isoform expression data from a linear model.

    Original API — preserved for backward compatibility.
    New code should use generate_data(SimConfig) instead.

    Model: Y = X @ B + U + E,  Y standardised to mean 0, var 1 per column.

    Parameters
    ----------
    n             : sample size
    p             : number of SNPs
    K             : number of isoforms
    architecture  : "shared sparse" | "isoform-specific sparse" | "mixed" |
                    "switching" | "dense infinitesimal" |
                    "sparse+infinitesimal" | "abundance-only" | "null"
                    (underscored variants accepted for CLI compatibility)
    h2            : per-isoform heritability from sparse causal SNPs
    p_causal      : fraction of SNPs that are causal
    p_shared      : fraction of causal SNPs shared across all K isoforms
    residual_corr : legacy alias for sigma_h
    sigma_h       : variance of correlated non-genetic noise U
    ld_structure  : "identity" (no LD) or "block" (AR(1), rho=0.5, block=5)
    ld_rho        : AR(1) within-block correlation; overrides ld_structure
    ld_block_size : block size for AR(1) LD
    h2_polygenic  : Scenario E: variance from a dense polygenic background
    seed          : RNG seed

    Returns
    -------
    dict with keys: X, Y, B_true, B_sparse, R, C, S, Sigma_E_true, V_noise,
                    sigma_h, h2_polygenic
    """
    # ── normalise sigma_h / residual_corr ─────────────────────────────────────
    if sigma_h is None:
        sigma_h = float(residual_corr)
    else:
        sigma_h = float(sigma_h)

    sigma_e2 = 1.0 - h2 - sigma_h
    if sigma_e2 < -1e-8:
        raise ValueError(
            f"h2={h2} + sigma_h={sigma_h} = {h2 + sigma_h:.3f} > 1.0. "
            "No variance left for independent noise E."
        )
    sigma_e2 = max(sigma_e2, 0.0)

    _ARCH_ALIASES = {
        "shared_sparse":           "shared sparse",
        "isoform_specific_sparse": "isoform-specific sparse",
        "dense_infinitesimal":     "dense infinitesimal",
        "sparse_infinitesimal":    "sparse+infinitesimal",
        "abundance_only":          "abundance-only",
    }
    arch = _ARCH_ALIASES.get(architecture, architecture)

    rng = np.random.default_rng(seed)

    # ── genotype matrix X ──────────────────────────────────────────────────────
    if ld_rho is not None and ld_rho > 0.0:
        X = _ar1_block_genotypes(n, p, ld_rho, ld_block_size, rng)
    elif ld_structure == "block":
        X = _ar1_block_genotypes(n, p, rho=0.5, block_size=ld_block_size, rng=rng)
    else:
        X = rng.standard_normal((n, p))
        std = X.std(axis=0)
        std = np.where(std < 1e-10, 1.0, std)
        X = (X - X.mean(axis=0)) / std

    # ── effect matrix B ────────────────────────────────────────────────────────
    if arch == "null":
        B_sparse = np.zeros((p, K))

    elif arch in ("shared sparse", "isoform-specific sparse"):
        effective_shared = 1.0 if arch == "shared sparse" else 0.0
        B_sparse = _simB_isotwas(p, K, p_causal, effective_shared, h2, rng)

    elif arch == "mixed":
        B_sparse = _simB_isotwas(p, K, p_causal, p_shared, h2, rng)

    elif arch == "switching":
        n_causal = max(1, int(p * p_causal))
        causal = rng.choice(p, n_causal, replace=False)
        B_sparse = np.zeros((p, K))
        for j in causal:
            b = rng.standard_normal(K)
            b -= b.mean()
            B_sparse[j, :] = b
        if np.any(B_sparse != 0):
            gv = np.var(X @ B_sparse, axis=0).mean()
            if gv > 0:
                B_sparse *= np.sqrt(h2 / gv)

    elif arch == "dense infinitesimal":
        B_sparse = rng.standard_normal((p, K)) / np.sqrt(p)
        gv = np.var(X @ B_sparse, axis=0).mean()
        if gv > 0:
            B_sparse *= np.sqrt(h2 / gv)

    elif arch == "sparse+infinitesimal":
        n_causal = max(1, int(p * p_causal))
        causal = rng.choice(p, n_causal, replace=False)
        B_sparse = np.zeros((p, K))
        for j in causal:
            B_sparse[j, :] = rng.standard_normal(K)
        B_sparse += rng.standard_normal((p, K)) * 0.1 / np.sqrt(p)
        gv = np.var(X @ B_sparse, axis=0).mean()
        if gv > 0:
            B_sparse *= np.sqrt(h2 / gv)

    elif arch == "abundance-only":
        n_causal = max(1, int(p * p_causal))
        causal = rng.choice(p, n_causal, replace=False)
        abundance_dir = np.ones(K) / np.sqrt(K)
        B_sparse = np.zeros((p, K))
        for j in causal:
            B_sparse[j, :] = rng.standard_normal() * abundance_dir
        gv = np.var(X @ B_sparse, axis=0).mean()
        if gv > 0:
            B_sparse *= np.sqrt(h2 / gv)

    else:
        raise ValueError(f"Unknown architecture: '{architecture}'")

    # ── Scenario E: polygenic background ──────────────────────────────────────
    if h2_polygenic > 0.0:
        B_poly = _polygenic_B(p, K, h2_polygenic, rng)
        B_total = B_sparse + B_poly
    else:
        B_total = B_sparse.copy()

    # ── noise ──────────────────────────────────────────────────────────────────
    V_noise = np.eye(K)
    if sigma_h > 0.0:
        U, V_noise = _sample_matrix_normal_U(n, K, sigma_h, rng)
    else:
        U = np.zeros((n, K))

    E = (rng.standard_normal((n, K)) * np.sqrt(sigma_e2)
         if sigma_e2 > 0.0 else np.zeros((n, K)))

    Y_raw = X @ B_total + U + E

    # ── standardise Y ─────────────────────────────────────────────────────────
    Y_mean = Y_raw.mean(axis=0)
    Y_std  = Y_raw.std(axis=0)
    Y_std  = np.where(Y_std < 1e-10, 1.0, Y_std)
    Y      = (Y_raw - Y_mean) / Y_std

    B_true_std   = B_total  / Y_std[np.newaxis, :]
    B_sparse_std = B_sparse / Y_std[np.newaxis, :]
    Sigma_E_std  = (
        (sigma_e2 * np.eye(K) + sigma_h * V_noise)
        / np.outer(Y_std, Y_std)
    )

    # ── sufficient statistics (n denominator — legacy convention) ─────────────
    R = X.T @ X / n
    C = X.T @ Y / n
    S = Y.T @ Y / n

    return {
        "X":            X,
        "Y":            Y,
        "B_true":       B_true_std,
        "B_sparse":     B_sparse_std,
        "R":            R,
        "C":            C,
        "S":            S,
        "Sigma_E_true": Sigma_E_std,
        "V_noise":      V_noise,
        "sigma_h":      sigma_h,
        "h2_polygenic": h2_polygenic,
    }
