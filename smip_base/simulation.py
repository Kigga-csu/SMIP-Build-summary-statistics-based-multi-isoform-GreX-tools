"""
smip/simulation.py — isoTWAS-matched multivariate isoform expression simulation.

Full generative model
---------------------
  Y = X @ B + U + E

  X : n × p genotype matrix
      identity (ld_rho=0): columns i.i.d. N(0,1), standardised
      AR(1) block  (ld_rho>0): within-block AR(1) of size ld_block_size

  B : p × K effect matrix — exact isoTWAS simB mechanics
      n_qtls = max(1, floor(p_causal * p))
      S_shared ~ sample(p, floor(p_shared * n_qtls))   [same rows for all K]
      per isoform: S_k ~ sample(complement, n_qtls - |S_shared|)
      B[S_k ∪ S_shared, k] ~ N(0,  sqrt(h2 / n_qtls))
      Expected genetic variance per isoform = h2 by construction.

      Scenario E extension — polygenic background (h2_polygenic > 0):
        B_sparse  = above sparse component
        B_poly    ~ N(0, sqrt(h2_polygenic / p))  (every entry, i.i.d.)
        B_true    = B_sparse + B_poly
        B_sparse  is also returned separately for support-recovery evaluation.

  U : n × K non-genetic correlated noise — isoTWAS Matrix Normal
      V = simulateCorr(K, -0.4, 0.4)   [K×K isoform covariance, near-correlation]
      U[i, :] ~ MVN(0, sigma_h * V)    independently for each sample i
      (Fast approximation of MatrixNormal(0, sigma_h*W, sigma_h*V) with W ≈ I_n)

  E : n × K independent noise
      sigma_e² = 1 - h2 - sigma_h   (must be ≥ 0)
      E[i, :] ~ MVN(0, sigma_e² * I_K)

Backward-compatible parameters
-------------------------------
  residual_corr  → alias for sigma_h (old name kept)
  ld_structure   → "identity" | "block"; overridden by ld_rho if provided
  architecture   → old strings ("shared sparse", "isoform-specific sparse", …)
                   still accepted; new strings ("shared_sparse", …) also work
"""

from __future__ import annotations

import numpy as np


# ── internal helpers ──────────────────────────────────────────────────────────

def _ar1_block_genotypes(
    n: int,
    p: int,
    rho: float,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a standardised n × p genotype matrix with AR(1) block LD.

    SNPs are grouped into blocks of `block_size`. Within each block:
        X[:, j] = rho * X[:, j-1] + sqrt(1 - rho²) * eps_j
    Blocks are mutually independent. All columns are standardised to
    zero mean and unit variance after generation.
    """
    X = np.zeros((n, p))
    n_blocks = int(np.ceil(p / block_size))
    for b in range(n_blocks):
        start = b * block_size
        end   = min(start + block_size, p)
        X[:, start] = rng.standard_normal(n)
        for j in range(start + 1, end):
            X[:, j] = rho * X[:, j - 1] + np.sqrt(max(1.0 - rho ** 2, 0.0)) * rng.standard_normal(n)
    # standardise
    mu  = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-10, 1.0, std)
    return (X - mu) / std


def _simulate_corr(
    dim: int,
    low: float,
    high: float,
    rng: np.random.Generator,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    isoTWAS simulateCorr(): random PSD covariance matrix.

        mat  ~ Uniform(low, high)^{dim×dim},  diag(mat) = 1
        tmt  = mat @ mat.T   (PSD by construction)
        out  = round(tmt / max(tmt), 3)
    """
    mat = rng.uniform(low, high, (dim, dim))
    np.fill_diagonal(mat, 1.0)
    tmt = mat @ mat.T
    max_val = tmt.max()
    out = np.round(tmt / max_val, 3) if max_val > 0 else np.eye(dim)
    # regularise to ensure strict PD
    out += epsilon * np.eye(dim)
    return out


def _sample_matrix_normal_U(
    n: int,
    K: int,
    sigma_h: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample U ≈ MatrixNormal(0, sigma_h * W, sigma_h * V) via fast approximation.

    Since W (n×n sample correlation) has entries ~ U(-0.02, 0.02), it is
    near-identity for any n.  The exact sample from MatrixNormal collapses to:
        U[i, :] ~ MVN(0, sigma_h * V),   independently for i = 1, …, n

    Returns
    -------
    U : n × K noise matrix
    V : K × K isoform covariance matrix (returned so S encodes it correctly)
    """
    V = _simulate_corr(K, -0.4, 0.4, rng)
    Sigma_U = sigma_h * V
    # Cholesky of isoform covariance
    try:
        L = np.linalg.cholesky(Sigma_U)
    except np.linalg.LinAlgError:
        # fallback: diagonal approximation
        L = np.diag(np.sqrt(np.maximum(np.diag(Sigma_U), 0.0)))
    Z = rng.standard_normal((n, K))
    U = Z @ L.T
    return U, V


def _simB_isotwas(
    p: int,
    K: int,
    p_causal: float,
    p_shared: float,
    h2: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Exact Python port of the isoTWAS simB() function.

    Parameters
    ----------
    p         : number of SNPs
    K         : number of isoforms
    p_causal  : fraction of SNPs that are causal (per isoform)
    p_shared  : fraction of causal SNPs shared across ALL isoforms
    h2        : per-isoform heritability
                Effects drawn from N(0, sqrt(h2 / n_qtls)) so that
                E[genetic variance per isoform] = h2.

    Returns
    -------
    B : p × K effect matrix (sparse)
    """
    B = np.zeros((p, K))
    n_qtls   = max(1, int(p_causal * p))
    n_shared = int(p_shared * n_qtls)
    effect_sd = np.sqrt(h2 / n_qtls)

    which_shared: np.ndarray = (
        rng.choice(p, n_shared, replace=False) if n_shared > 0
        else np.empty(0, dtype=int)
    )
    complement = np.setdiff1d(np.arange(p), which_shared)
    n_specific = n_qtls - n_shared   # isoform-specific count per column

    for k in range(K):
        c_qtls: np.ndarray = (
            rng.choice(complement, n_specific, replace=False)
            if n_specific > 0 and len(complement) >= n_specific
            else complement[:n_specific]
        )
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
    Dense infinitesimal background effect matrix for Scenario E.

    Every entry is drawn i.i.d. ~ N(0, sqrt(h2_polygenic / p)).
    Expected genetic variance contributed per isoform = h2_polygenic.
    """
    effect_sd = np.sqrt(h2_polygenic / p)
    return rng.normal(0.0, effect_sd, (p, K))


# ── public API ────────────────────────────────────────────────────────────────

def simulate_gene_data(
    n: int,
    p: int,
    K: int,
    architecture: str,
    h2: float,
    p_causal: float,
    p_shared: float = 1.0,
    residual_corr: float = 0.0,       # backward-compat alias for sigma_h
    sigma_h: float | None = None,      # correlated non-genetic noise variance
    ld_structure: str = "identity",    # backward-compat: "identity" | "block"
    ld_rho: float | None = None,       # AR(1) LD correlation (overrides ld_structure)
    ld_block_size: int = 5,            # SNPs per AR(1) block
    h2_polygenic: float = 0.0,         # Scenario E: polygenic background variance
    seed: int | None = None,
) -> dict:
    """
    Simulate multivariate isoform expression data from a linear model.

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
                    (0 = fully isoform-specific; 1 = fully shared)
    residual_corr : legacy alias for sigma_h (overridden if sigma_h is set)
    sigma_h       : variance of correlated non-genetic noise U
    ld_structure  : "identity" (no LD) or "block" (AR(1), rho=0.5, block=5)
    ld_rho        : AR(1) within-block correlation; if set, overrides ld_structure
    ld_block_size : block size for AR(1) LD (default 5)
    h2_polygenic  : Scenario E: variance from a dense polygenic background;
                    B_true = B_sparse + B_polygenic; B_sparse returned separately
    seed          : RNG seed

    Returns
    -------
    dict with keys:
        X, Y, B_true, B_sparse, R, C, S, Sigma_E_true, V_noise
        (B_sparse == B_true when h2_polygenic == 0)
    """
    # ── normalise sigma_h / residual_corr ─────────────────────────────────────
    if sigma_h is None:
        sigma_h = float(residual_corr)
    else:
        sigma_h = float(sigma_h)

    # ── validate variance decomposition ───────────────────────────────────────
    sigma_e2 = 1.0 - h2 - sigma_h
    if sigma_e2 < -1e-8:
        raise ValueError(
            f"h2={h2} + sigma_h={sigma_h} = {h2 + sigma_h:.3f} > 1.0. "
            "No variance left for independent noise E."
        )
    sigma_e2 = max(sigma_e2, 0.0)

    # ── normalise architecture string (underscore ↔ space) ────────────────────
    _ARCH_ALIASES = {
        "shared_sparse":            "shared sparse",
        "isoform_specific_sparse":  "isoform-specific sparse",
        "dense_infinitesimal":      "dense infinitesimal",
        "sparse_infinitesimal":     "sparse+infinitesimal",
        "abundance_only":           "abundance-only",
    }
    arch = _ARCH_ALIASES.get(architecture, architecture)

    rng = np.random.default_rng(seed)

    # ── genotype matrix X ──────────────────────────────────────────────────────
    # Priority: explicit ld_rho > ld_structure="block" > identity
    if ld_rho is not None and ld_rho > 0.0:
        X = _ar1_block_genotypes(n, p, ld_rho, ld_block_size, rng)
    elif ld_structure == "block":
        X = _ar1_block_genotypes(n, p, rho=0.5, block_size=ld_block_size, rng=rng)
    else:
        X = rng.standard_normal((n, p))
        X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) < 1e-10, 1.0, X.std(axis=0))

    # ── effect matrix B (isoTWAS simB for primary architectures) ──────────────
    use_isotwas_simB = arch in {
        "shared sparse", "isoform-specific sparse", "mixed",
    }

    if arch == "null":
        B_sparse = np.zeros((p, K))

    elif arch in ("shared sparse", "isoform-specific sparse"):
        # map to p_shared
        effective_shared = 1.0 if arch == "shared sparse" else 0.0
        B_sparse = _simB_isotwas(p, K, p_causal, effective_shared, h2, rng)

    elif arch == "mixed":
        B_sparse = _simB_isotwas(p, K, p_causal, p_shared, h2, rng)

    elif arch == "switching":
        n_causal = max(1, int(p * p_causal))
        causal   = rng.choice(p, n_causal, replace=False)
        B_sparse = np.zeros((p, K))
        for j in causal:
            b = rng.standard_normal(K)
            b -= b.mean()           # effects sum to zero (psi-QTL)
            B_sparse[j, :] = b
        # scale to h2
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
        causal   = rng.choice(p, n_causal, replace=False)
        B_sparse = np.zeros((p, K))
        for j in causal:
            B_sparse[j, :] = rng.standard_normal(K)
        B_sparse += rng.standard_normal((p, K)) * 0.1 / np.sqrt(p)
        gv = np.var(X @ B_sparse, axis=0).mean()
        if gv > 0:
            B_sparse *= np.sqrt(h2 / gv)

    elif arch == "abundance-only":
        n_causal      = max(1, int(p * p_causal))
        causal        = rng.choice(p, n_causal, replace=False)
        abundance_dir = np.ones(K) / np.sqrt(K)
        B_sparse      = np.zeros((p, K))
        for j in causal:
            B_sparse[j, :] = rng.standard_normal() * abundance_dir
        gv = np.var(X @ B_sparse, axis=0).mean()
        if gv > 0:
            B_sparse *= np.sqrt(h2 / gv)

    else:
        raise ValueError(f"Unknown architecture: '{architecture}'")

    # ── Scenario E: add polygenic background ──────────────────────────────────
    if h2_polygenic > 0.0:
        B_poly  = _polygenic_B(p, K, h2_polygenic, rng)
        B_total = B_sparse + B_poly
    else:
        B_poly  = np.zeros((p, K))
        B_total = B_sparse.copy()

    # ── non-genetic correlated noise U ────────────────────────────────────────
    V_noise = np.eye(K)   # default: no isoform correlation
    if sigma_h > 0.0:
        U, V_noise = _sample_matrix_normal_U(n, K, sigma_h, rng)
    else:
        U = np.zeros((n, K))

    # ── independent noise E ───────────────────────────────────────────────────
    if sigma_e2 > 0.0:
        E = rng.standard_normal((n, K)) * np.sqrt(sigma_e2)
    else:
        E = np.zeros((n, K))

    # ── assemble raw Y ────────────────────────────────────────────────────────
    Y_raw = X @ B_total + U + E

    # ── standardise Y to mean 0, var 1 per isoform ───────────────────────────
    Y_mean = Y_raw.mean(axis=0)
    Y_std  = Y_raw.std(axis=0)
    Y_std  = np.where(Y_std < 1e-10, 1.0, Y_std)
    Y      = (Y_raw - Y_mean) / Y_std

    # rescale B and noise components to the standardised scale
    B_true_std   = B_total / Y_std[np.newaxis, :]
    B_sparse_std = B_sparse / Y_std[np.newaxis, :]
    Sigma_E_std  = (sigma_e2 * np.eye(K) + sigma_h * V_noise) / np.outer(Y_std, Y_std)

    # ── sufficient statistics ─────────────────────────────────────────────────
    R = X.T @ X / n          # p × p  LD matrix
    C = X.T @ Y / n          # p × K  marginal correlations
    S = Y.T @ Y / n          # K × K  expression covariance

    return {
        "X":            X,
        "Y":            Y,
        "B_true":       B_true_std,     # full B (sparse + polygenic if Scenario E)
        "B_sparse":     B_sparse_std,   # sparse component only (for support metrics)
        "R":            R,
        "C":            C,
        "S":            S,
        "Sigma_E_true": Sigma_E_std,
        "V_noise":      V_noise,        # K×K isoform covariance from U
        "sigma_h":      sigma_h,
        "h2_polygenic": h2_polygenic,
    }
