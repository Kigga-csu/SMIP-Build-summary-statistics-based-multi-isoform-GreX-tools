"""
SMIP-SuSiE: Multivariate isoform fine-mapping via susieR (rpy2 bridge).

Uses susieR::susie_rss() — the summary-statistics interface — independently
for each isoform (trait), then combines Posterior Inclusion Probabilities
across isoforms into a single per-SNP combined PIP.

Design rationale
----------------
SuSiE is the gold standard for Bayesian fine-mapping in high-LD regions:
it returns calibrated PIPs and credible sets that sparse-group FISTA
cannot provide (FISTA gives a point estimate with no posterior uncertainty).
The multivariate extension runs K univariate fits, one per isoform, because:
  (a) the multi-trait SuSiE (mvSuSiE) is still experimental in susieR
  (b) the per-isoform PIPs can be combined via the union formula to yield
      a "any-isoform" PIP that captures the full signal across isoforms.

Effect size scale
-----------------
susieR returns mu in units of z/sqrt(n-1) — the z-score OLS scale.
This differs from the Pearson-r scale (C matrix) for strong signals (|z|>>1).
We convert back: r_j = mu_j * sqrt(n-1) / sqrt(mu_j^2*(n-1) + n-2)
so that B_ is on the same scale as C, enabling score_summary() comparison.

Requirements
------------
  pip install 'rpy2==3.5.16'   (for R 4.4.x)
  Rscript -e "install.packages('susieR')"

Usage
-----
  from smip.models.smip_susie import SMIPSuSiE
  model = SMIPSuSiE(n=249, L=10)
  model.fit(R, C, S=S)
  pip = model.get_pip(combined=True)           # shape (p,)
  cs  = model.get_credible_sets()              # list of K dicts
"""

import warnings
import numpy as np
from .base import BaseModel


def _load_susieR():
    """Import rpy2 + susieR; raise a helpful message if unavailable."""
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.packages import importr
        numpy2ri.activate()
        susieR = importr("susieR")
        return ro, susieR
    except ImportError as e:
        raise ImportError(
            "rpy2 is required for SMIPSuSiE. Install with:\n"
            "  pip install 'rpy2==3.5.16'\n"
            "and ensure susieR is installed in R:\n"
            "  Rscript -e \"install.packages('susieR')\""
        ) from e
    except Exception as e:
        raise RuntimeError(
            f"Failed to load susieR via rpy2: {e}\n"
            "Check: Rscript -e \"library(susieR); cat(packageVersion('susieR'))\""
        ) from e


class SMIPSuSiE(BaseModel):
    """
    SMIP-SuSiE: per-isoform SuSiE-RSS with combined PIPs.

    Parameters
    ----------
    n : int              — sample size (required for susie_rss)
    L : int              — maximum number of causal signals per isoform [5]
                          Use L=10 for standard regions, L=5 for high-LD (MHC).
    prior_variance : float — prior variance on effect sizes [0.2]
    coverage : float     — credible set coverage level [0.95]
    min_abs_corr : float — minimum purity threshold for credible sets [0.5]
    max_iter : int       — susie inner EM iterations [500]
    tol : float          — convergence tolerance [1e-3]
    residual_variance : float or None — if None, estimated by susieR
    verbose : bool       — if True, print susieR iteration objectives
    """

    def __init__(
        self,
        n,
        L=5,
        prior_variance=0.2,
        coverage=0.95,
        min_abs_corr=0.5,
        max_iter=500,
        tol=1e-3,
        residual_variance=None,
        verbose=False,
    ):
        super().__init__()
        if n is None or n <= 0:
            raise ValueError("n (sample size) must be a positive integer.")
        self.n = int(n)
        self.L = L
        self.prior_variance = prior_variance
        self.coverage = coverage
        self.min_abs_corr = min_abs_corr
        self.max_iter = max_iter
        self.tol = tol
        self.residual_variance = residual_variance
        self.verbose = verbose

    def fit(self, R, C, S=None, **kwargs):
        """
        Run susie_rss independently for each of the K isoforms.

        Parameters
        ----------
        R : np.ndarray (p, p)  — LD matrix X^T X / n
        C : np.ndarray (p, K)  — cross-product X^T Y / n (≈ Pearson r per column)
        S : ignored (kept for API compatibility)
        """
        ro, susieR = _load_susieR()

        p, K = C.shape

        # ── Convert C[:, k] → z-scores ──────────────────────────────────────
        # C[j,k] ≈ r_{jk} (Pearson correlation).
        # z_{jk} = r * sqrt(n-2) / sqrt(1 - r^2)  ≡ t-statistic from simple OLS.
        r_clipped = np.clip(C, -1 + 1e-6, 1 - 1e-6)
        Z = r_clipped * np.sqrt(self.n - 2) / np.sqrt(1.0 - r_clipped ** 2)

        # ── Ensure R is a valid correlation matrix ───────────────────────────
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)

        # Pass R to R-land once
        R_r = ro.r["matrix"](
            ro.FloatVector(R.ravel(order='F')), nrow=p, ncol=p
        )

        # ── Build R-level wrapper that suppresses warnings for non-verbose mode
        if not self.verbose:
            _susie_fn = ro.r(
                "function(z, R, n, L, prior_variance, coverage, "
                "min_abs_corr, max_iter, tol, verbose) "
                "suppressWarnings(susieR::susie_rss("
                "z=z, R=R, n=n, L=L, prior_variance=prior_variance, "
                "coverage=coverage, min_abs_corr=min_abs_corr, "
                "max_iter=max_iter, tol=tol, verbose=verbose))"
            )
        else:
            _susie_fn = ro.r(
                "function(z, R, n, L, prior_variance, coverage, "
                "min_abs_corr, max_iter, tol, verbose) "
                "susieR::susie_rss("
                "z=z, R=R, n=n, L=L, prior_variance=prior_variance, "
                "coverage=coverage, min_abs_corr=min_abs_corr, "
                "max_iter=max_iter, tol=tol, verbose=verbose)"
            )

        pip_matrix = np.zeros((p, K))
        posterior_means_raw = np.zeros((p, K))   # in susieR z/sqrt(n-1) scale
        credible_sets = []
        n_not_converged = 0

        for k in range(K):
            z_r = ro.FloatVector(Z[:, k].tolist())
            try:
                fit_k = _susie_fn(
                    z=z_r,
                    R=R_r,
                    n=self.n,
                    L=self.L,
                    prior_variance=float(self.prior_variance),
                    coverage=float(self.coverage),
                    min_abs_corr=float(self.min_abs_corr),
                    max_iter=self.max_iter,
                    tol=float(self.tol),
                    verbose=self.verbose,
                )
            except Exception as e:
                warnings.warn(
                    f"susie_rss failed for isoform {k}: {e}. PIPs set to 0.",
                    RuntimeWarning, stacklevel=2,
                )
                credible_sets.append({"cs": [], "converged": False, "isoform_k": k})
                continue

            # ── Extract PIP ──────────────────────────────────────────────────
            pip_k = np.array(ro.r["as.numeric"](fit_k.rx2("pip")))
            pip_matrix[:, k] = pip_k

            # ── Extract posterior means (raw susieR scale: z/sqrt(n-1)) ──────
            alpha = np.array(ro.r["as.matrix"](fit_k.rx2("alpha")))   # L × p
            mu    = np.array(ro.r["as.matrix"](fit_k.rx2("mu")))      # L × p
            posterior_means_raw[:, k] = (alpha * mu).sum(axis=0)

            # ── Convergence ──────────────────────────────────────────────────
            converged = bool(ro.r["as.logical"](fit_k.rx2("converged"))[0])
            if not converged:
                n_not_converged += 1

            # ── Credible sets ────────────────────────────────────────────────
            cs_list = _extract_cs(fit_k, ro)
            credible_sets.append({"cs": cs_list, "converged": converged, "isoform_k": k})

            if self.verbose:
                print(f"  isoform {k}: converged={converged}, "
                      f"n_cs={len(cs_list)}, max_pip={pip_k.max():.3f}")

        if n_not_converged > 0:
            warnings.warn(
                f"{n_not_converged}/{K} isoforms did not converge in {self.max_iter} "
                "susie_rss iterations. PIPs and credible sets are still reported but "
                "may be less reliable. Consider increasing max_iter or reducing L.",
                RuntimeWarning, stacklevel=2,
            )

        # ── Convert posterior means to Pearson-r / C scale ──────────────────
        # susieR mu is in z/sqrt(n-1) scale. Convert via inverse of C→z formula:
        #   C = z / sqrt(z^2 + n-2)  ⟹  z = C*sqrt(n-2)/sqrt(1-C^2)
        # mu_raw ≈ z / sqrt(n-1), so z_approx = mu_raw * sqrt(n-1)
        z_from_mu = posterior_means_raw * np.sqrt(self.n - 1)
        B_corr = z_from_mu / np.sqrt(np.maximum(z_from_mu ** 2 + self.n - 2, 1e-12))

        # ── Combined PIP: P(any isoform causal at j) ─────────────────────────
        pip_combined = 1.0 - np.prod(1.0 - pip_matrix, axis=1)

        self.pip_per_isoform_ = pip_matrix
        self.pip_combined_    = pip_combined
        self.credible_sets_   = credible_sets
        self.B_               = B_corr        # Pearson-r scale, for score_summary
        self._pip_matrix_for_score = pip_matrix
        self._C_cache = C                     # cached for PIP-weighted R²
        return self

    # ── accessors ─────────────────────────────────────────────────────────────

    def get_pip(self, combined=True):
        """
        combined=True  → shape (p,): P(any isoform causal) per SNP
        combined=False → shape (p, K): per-isoform PIPs
        """
        return self.pip_combined_ if combined else self.pip_per_isoform_

    def get_credible_sets(self):
        """
        List of length K. Each element: dict with 'cs' (list of credible sets),
        'converged' (bool), 'isoform_k' (int).
        """
        return self.credible_sets_

    def score_summary(self, R, C, S, n=None):
        """
        Residual-covariance R² — identical formula to BaseModel.score_summary.

        Delegates to the base implementation using self.B_ (posterior-mean
        coefficients) so SuSiE is evaluated on the same scale as every other
        model.  The PIP-weighted approximation previously used here was
        mathematically inconsistent with the residual-variance definition used
        by all other SMIP models, making cross-model R² comparisons invalid.

        n falls back to self.n (stored at construction) when not supplied.
        """
        if self.B_ is None:
            raise ValueError("Model must be fitted before scoring.")
        _n = n if n is not None else self.n
        result = super().score_summary(R, C, S, n=_n)
        result["n_nonzero_snps"] = int(np.sum(self.pip_combined_ >= 0.1))
        return result

    def get_params(self):
        return {
            "n": self.n, "L": self.L,
            "prior_variance": self.prior_variance,
            "coverage": self.coverage,
        }


# ── helper ────────────────────────────────────────────────────────────────────

def _extract_cs(fit_k, ro):
    """Parse credible sets from a susieR fit object."""
    cs_list = []
    try:
        cs_r = fit_k.rx2("sets")
        cs_idx_r = cs_r.rx2("cs")
        purity_r = cs_r.rx2("purity")
        if cs_idx_r == ro.rinterface.NULL:
            return cs_list
        for idx in range(len(cs_idx_r)):
            snp_indices = np.array(ro.r["as.integer"](cs_idx_r[idx])) - 1  # 0-indexed
            try:
                purity_row = np.array(ro.r["as.numeric"](purity_r.rx(idx + 1, True)))
                min_corr = float(purity_row[0])
            except Exception:
                min_corr = float("nan")
            cs_list.append({
                "snp_indices": snp_indices.tolist(),
                "min_abs_corr": min_corr,
            })
    except Exception:
        pass
    return cs_list
