"""
SMIP: Summary-level Multivariate Isoform Prediction

Reconstructs isoTWAS-like upstream multi-response GReX weights using only
summary statistics (R, C, S) without requiring individual-level genotype data.
"""

from smip.simulation import simulate_gene_data

from smip.stats import build_C_from_summary, shrink_covariance, safe_inverse_psd
from smip.ld import load_ld, align_ld_to_summary, shrink_ld, nearest_psd, normalize_ld
from smip.transforms import helmert_basis, abundance_usage_transform
from smip.objectives import residual_covariance, loss_fixed_omega, grad_fixed_omega

from smip.models.smip_sg import SMIPSparseGroup, SMIPSparseGroupOmega, SMIPMVEnet
from smip.models.smip_mrce import SMIPMRCE
from smip.models.smip_susie import SMIPSuSiE
from smip.models.univariate import SummaryUnivariateElasticNet

from smip import io

__version__ = "0.1.0"
__all__ = [
    "simulate_gene_data",
    "build_C_from_summary",
    "shrink_covariance",
    "safe_inverse_psd",
    "load_ld",
    "align_ld_to_summary",
    "shrink_ld",
    "nearest_psd",
    "normalize_ld",
    "helmert_basis",
    "abundance_usage_transform",
    "residual_covariance",
    "loss_fixed_omega",
    "grad_fixed_omega",
    "SMIPSparseGroup",
    "SMIPSparseGroupOmega",
    "SMIPMVEnet",
    "SMIPMRCE",
    "SMIPSuSiE",
    "SummaryUnivariateElasticNet",
    "io",
]
