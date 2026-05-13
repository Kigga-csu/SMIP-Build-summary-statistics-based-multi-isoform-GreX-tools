"""
smip/sim_genotype.py — rpy2 bridge for MOSTWAS::simGeno (Route 3).

MOSTWAS::simGeno resamples n genotype vectors from a reference panel,
preserving the empirical LD structure. This is the gold-standard approach
used in the original isoTWAS simulations (SimulatePredictions_New.R).

This module wraps that call via rpy2 in-memory (no subprocess).
It falls back gracefully to AR(1) block genotypes when rpy2 or MOSTWAS
is not installed.

Usage::

    from smip.sim_genotype import route3_genotypes, load_plink_bed

    seed_matrix = load_plink_bed("path/to/plink_prefix")  # n_ref × p
    X = route3_genotypes(seed_matrix, n=500, rng=np.random.default_rng(0))

Dependencies
------------
  rpy2 >= 3.5.16  (already required by SMIPMSuSiE / susieR bridge)
  MOSTWAS R package: Rscript -e "remotes::install_github('bhattacharya-lab/MOSTWAS')"
  pandas-plink (optional, only for load_plink_bed): pip install pandas-plink
"""

from __future__ import annotations

import warnings

import numpy as np


# ── Private fallback (standalone; no imports from simulation.py) ─────────────

def _ar1_fallback(
    n: int,
    p: int,
    rho: float,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """AR(1) block genotypes — local copy to avoid circular import."""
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


# ── Public API ────────────────────────────────────────────────────────────────

def route3_genotypes(
    seed_matrix: np.ndarray,
    n: int,
    rng: np.random.Generator,
    rho_fallback: float = 0.8,
    block_size_fallback: int = 10,
) -> np.ndarray:
    """
    Resample n genotypes from seed_matrix using MOSTWAS::simGeno (rpy2).

    MOSTWAS::simGeno preserves the empirical haplotype LD structure of the
    reference panel — the same algorithm used in SimulatePredictions_New.R.

    Parameters
    ----------
    seed_matrix : ndarray, shape (n_ref, p)
        Reference genotype matrix (samples × SNPs), raw dosage {0,1,2} or
        pre-standardized. simGeno handles its own internal normalisation.
    n : int
        Number of new genotype vectors to simulate.
    rng : np.random.Generator
        NumPy Generator — used only in the AR(1) fallback path.
    rho_fallback : float
        Within-block AR(1) ρ for the fallback path (default 0.8).
    block_size_fallback : int
        Block size for the fallback path.

    Returns
    -------
    X : ndarray, shape (n, p)
        Column-standardized genotypes (mean = 0, ddof=1 std = 1 per SNP).
    """
    p = seed_matrix.shape[1]

    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri, default_converter
        from rpy2.robjects.packages import importr
        from rpy2.robjects.conversion import localconverter

        with localconverter(default_converter + numpy2ri.converter):
            # simGeno expects G: p_snps × n_ref (SNPs as rows)
            seed_r = ro.conversion.py2rpy(np.asfortranarray(seed_matrix.T))
            mostwas = importr("MOSTWAS")
            Z_r = mostwas.simGeno(seed_r, n)
            Z_np = np.asarray(ro.conversion.rpy2py(Z_r))  # n × p

        mu = Z_np.mean(axis=0)
        std = Z_np.std(axis=0, ddof=1)
        std = np.where(std < 1e-10, 1.0, std)
        return (Z_np - mu) / std

    except Exception as exc:
        warnings.warn(
            f"MOSTWAS::simGeno unavailable "
            f"({type(exc).__name__}: {exc}). "
            f"Falling back to AR(1) block genotypes "
            f"(rho={rho_fallback}, block_size={block_size_fallback}).",
            RuntimeWarning,
            stacklevel=2,
        )
        return _ar1_fallback(n, p, rho_fallback, block_size_fallback, rng)


def load_plink_bed(bed_prefix: str) -> np.ndarray:
    """
    Load a PLINK binary .bed/.bim/.fam file set into a NumPy dosage matrix.

    Missing genotypes are imputed with the column mean.

    Parameters
    ----------
    bed_prefix : str
        Path prefix (without extension) for .bed/.bim/.fam files.

    Returns
    -------
    G : ndarray, shape (n_samples, n_snps)
        Dosage matrix {0, 1, 2}, missing values imputed with column mean.

    Requires
    --------
    pandas-plink: pip install pandas-plink
    """
    try:
        from pandas_plink import read_plink
    except ImportError as exc:
        raise ImportError(
            "pandas-plink is required for Route 3 genotype loading. "
            "Install it with: pip install pandas-plink"
        ) from exc

    _bim, _fam, G_raw = read_plink(bed_prefix, verbose=False)
    G = np.array(G_raw.compute(), dtype=float).T  # (n_samples, n_snps)

    col_means = np.nanmean(G, axis=0)
    for j in range(G.shape[1]):
        mask = np.isnan(G[:, j])
        if mask.any():
            G[mask, j] = col_means[j]

    return G
