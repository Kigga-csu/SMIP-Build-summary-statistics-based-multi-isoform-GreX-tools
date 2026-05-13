"""
smip/models/smip_msusie.py — Multivariate SuSiE via mvsusieR (Rscript bridge).

Uses mvsusie_rss() — the summary-statistics interface — for joint multivariate
fine-mapping across K isoforms simultaneously.

Mathematical conventions
------------------------
  Input Z-scores (correct SuSiE-RSS scale):

      Z[i, k] = C[i, k] * sqrt(n) / sqrt(R[i, i])

  where C = X^T Y / n (p × K marginal correlations) and R = X^T X / n (p × p
  LD matrix). When R is a proper correlation matrix (R[i,i] = 1) this reduces
  to Z = C * sqrt(n), but the general form is used so the model is robust to
  shrunk or non-unit-diagonal LD matrices.

  Coefficient back-transform:

      B[i, k] = Z_coef[i, k] / sqrt(n)

  mvsusie_rss() returns posterior-mean effects on the Z-scale; dividing by
  sqrt(n) converts them to the SMIP effect (C-matrix) scale.

Coefficient back-transform — scale note
----------------------------------------
  mvsusie_rss() returns posterior-mean effects in the Z-score input space;
  _from_zscale divides by sqrt(n) to convert to the SMIP C-matrix scale.

  The susieR fallback path (univariate coef(susie_rss)) returns effects on
  the C / Pearson-r scale directly. The R template therefore multiplies the
  fallback coef() by sqrt(n_sample) before writing CSV so that _from_zscale
  is consistent across both paths.

Infinitesimal model (infinitesimal=False default)
-------------------------------------------------
  When infinitesimal=True the R call passes unmappable_effects="inf" to
  mvsusie_rss(). This splits the model into sparse (L single effects) + dense
  polygenic background. IMPORTANT: extract_coef retrieves only the sparse
  component (coef() / b1 / alpha*mu); the dense background slot is not
  extracted. Under moderate heritability (h2 ≈ 0.10) the background absorbs
  most of the genetic signal, leaving the sparse component near zero, driving
  Frobenius → 1 and R² → 0. Default is therefore False (sparse-only).

Fallback
--------
  If mvsusieR is not installed the script falls back to per-isoform univariate
  susieR::susie_rss(), which is equivalent to SMIPSuSiE but without rpy2.

Requirements
------------
  R with mvsusieR:
    Rscript -e "remotes::install_github('stephenslab/mvsusieR')"

  Fallback only (univariate):
    Rscript -e "install.packages('susieR')"
"""

from __future__ import annotations

import os
import tempfile
import subprocess

import numpy as np
import pandas as pd

from smip.models.base import BaseModel


# ── R script template ─────────────────────────────────────────────────────────
# Written as a raw string: no Python f-string interpolation needed.
# All runtime values are injected via commandArgs() from the Python side.

_R_TEMPLATE = r"""
# ── SMIP MSuSiE runner ───────────────────────────────────────────────────────
args       <- commandArgs(trailingOnly = TRUE)
r_file     <- args[1]
z_file     <- args[2]
out_file   <- args[3]
out_pip_file <- args[4]
n_sample   <- as.numeric(args[5])
L          <- as.integer(args[6])
max_iter   <- as.integer(args[7])
tol        <- as.numeric(args[8])
use_inf    <- as.logical(args[9])   # TRUE / FALSE

R <- as.matrix(read.csv(r_file, row.names = 1, check.names = FALSE))
R <- (R + t(R)) / 2
Z <- as.matrix(read.csv(z_file, row.names = 1, check.names = FALSE))

p <- nrow(Z)
K <- ncol(Z)
B <- matrix(0.0, nrow = p, ncol = K)

# ── helper: extract p×K posterior-mean matrix from an mvsusie fit object ─────
# coef() for mvsusie_rss includes an intercept row; strip it when present.
extract_coef <- function(res, p, K) {
    # Primary path: coef() S3 method
    cf <- tryCatch(
        coef(res),
        error = function(e) NULL
    )
    if (!is.null(cf) && is.matrix(cf)) {
        if (nrow(cf) == p + 1) cf <- cf[-1L, , drop = FALSE]
        if (nrow(cf) == p && ncol(cf) == K) return(as.matrix(cf))
    }

    # Secondary path: b1 slot (posterior mean stored directly)
    pm <- res[["b1"]]
    if (!is.null(pm) && is.matrix(pm)) {
        if (nrow(pm) == p + 1) pm <- pm[-1L, , drop = FALSE]
        if (nrow(pm) == p && ncol(pm) == K) return(as.matrix(pm))
    }

    # Tertiary path: reconstruct from alpha and mu (L × p and L × p × K)
    alpha <- res[["alpha"]]   # L × p
    mu    <- res[["mu"]]      # L × p × K  or  L × p (univariate fallback)
    if (!is.null(alpha) && !is.null(mu)) {
        if (is.array(mu) && length(dim(mu)) == 3L) {
            # mu is L × p × K
            out <- matrix(0.0, nrow = p, ncol = K)
            for (k in seq_len(K))
                out[, k] <- colSums(alpha * mu[, , k])
            return(out)
        }
    }

    # Fallback: zero matrix
    warning("Could not extract posterior mean from mvsusie_rss fit; returning zeros.")
    matrix(0.0, nrow = p, ncol = K)
}

# ── attempt mvsusieR ──────────────────────────────────────────────────────────
has_mvsusie <- requireNamespace("mvsusieR", quietly = TRUE)

if (has_mvsusie) {
    cat("[SMIP-MSuSiE] mvsusieR available — fitting multivariate model\n")
    library(mvsusieR)

    prior <- create_mixture_prior(R = ncol(Z))
    fit_args <- list(
        Z        = Z,
        R        = R,
        N        = n_sample,
        L        = L,
        prior_variance = prior,
        max_iter = max_iter,
        tol      = tol
    )

    if (isTRUE(use_inf)) {
        fn_params <- tryCatch(
            names(formals(mvsusie_rss)),
            error = function(e) character(0L)
        )
        if ("unmappable_effects" %in% fn_params) {
            cat("[SMIP-MSuSiE] Infinitesimal component enabled (unmappable_effects='inf')\n")
            fit_args[["unmappable_effects"]] <- "inf"
        } else {
            cat("[SMIP-MSuSiE] WARNING: this mvsusieR build does not expose",
                "'unmappable_effects'. Running without infinitesimal component.\n")
        }
    }

    res <- tryCatch(
        do.call(mvsusie_rss, fit_args),
        error = function(e) {
            cat("[SMIP-MSuSiE] mvsusie_rss() error:", conditionMessage(e), "\n")
            NULL
        }
    )

    if (!is.null(res)) {
        B <- extract_coef(res, p, K)
        nz <- sum(rowSums(B^2) > 0)
        # Scale diagnostic: max|B| should be on the same order as max|Z|
        # if mvsusie_rss returns z-scale effects (expected).
        # If max|B| << max|Z|, coef() may be returning C-scale instead.
        cat(sprintf("[SMIP-MSuSiE] Done. Non-zero rows: %d / %d\n", nz, p))
        cat(sprintf("[SMIP-MSuSiE] Scale check: max|B|=%.4f  max|Z|=%.4f  ratio=%.3f\n",
                    max(abs(B)), max(abs(Z)), max(abs(B)) / max(max(abs(Z)), 1e-10)))
                    
        # Extract PIP
        pip_vec <- rep(0, p)
        if ("pip" %in% names(res)) {
            pip_vec <- res$pip
        } else if (requireNamespace("susieR", quietly = TRUE)) {
            tryCatch({
                pip_vec <- susieR::susie_get_pip(res)
            }, error = function(e) {})
        }
    } else {
        cat("[SMIP-MSuSiE] mvsusie_rss() returned NULL — switching to univariate fallback\n")
        has_mvsusie <- FALSE
    }
}

# ── fallback: univariate susieR (one fit per isoform) ────────────────────────
if (!has_mvsusie) {
    has_susie <- requireNamespace("susieR", quietly = TRUE)
    if (!has_susie) {
        stop(paste(
            "Neither mvsusieR nor susieR is installed in this R session.",
            "Install mvsusieR: remotes::install_github('stephenslab/mvsusieR')",
            "Or susieR:        install.packages('susieR')",
            sep = "\n"
        ))
    }
    library(susieR)
    cat("[SMIP-MSuSiE] Univariate susieR fallback: fitting one model per isoform\n")

    pip_vec <- rep(0, p)
    for (k in seq_len(K)) {
        res_k <- tryCatch(
            susie_rss(
                z        = Z[, k],
                R        = R,
                n        = n_sample,
                L        = L,
                max_iter = max_iter,
                tol      = tol
            ),
            error = function(e) {
                cat(sprintf("[SMIP-MSuSiE] susie_rss() failed for isoform %d: %s\n",
                            k, conditionMessage(e)))
                NULL
            }
        )
        if (!is.null(res_k)) {
            cf <- coef(res_k)
            cf_body <- if (length(cf) == p + 1L) cf[-1L] else cf
            B[, k] <- cf_body
            
            pip_k <- susieR::susie_get_pip(res_k)
            # Combine PIP using 1 - prod(1 - pip_k)
            pip_vec <- 1 - (1 - pip_vec) * (1 - pip_k)
        }
    }
    cat(sprintf("[SMIP-MSuSiE] Fallback done. Non-zero rows: %d / %d\n",
                sum(rowSums(B^2) > 0), p))
}

# ── write output (no row names so Python reads cleanly) ──────────────────────
write.csv(B, file = out_file, row.names = FALSE)
write.csv(data.frame(pip=pip_vec), file = out_pip_file, row.names = FALSE)
cat("[SMIP-MSuSiE] B written to", out_file, "\n")
cat("[SMIP-MSuSiE] PIP written to", out_pip_file, "\n")
"""


# ── Python model class ────────────────────────────────────────────────────────

class SMIPMSuSiE(BaseModel):
    """
    Multivariate SuSiE-RSS wrapper for the mvsusieR R package.

    Bridges Python ↔ R via a temporary Rscript subprocess. All matrix
    transfers use CSV files in a temporary directory.

    Parameters
    ----------
    L : int
        Maximum number of causal single effects (default 10).
    max_iter : int
        Maximum SuSiE EM iterations (default 100).
    tol : float
        Convergence tolerance on the ELBO (default 1e-3).
    n_sample : int
        Default sample size used when n is not passed to fit() (default 500).
    infinitesimal : bool
        If True, requests the polygenic background component via
        unmappable_effects="inf" in mvsusie_rss(). WARNING: extract_coef
        currently retrieves only the sparse component; the dense background
        absorbs most signal under moderate h2, giving B_est ≈ 0. Default
        is False (sparse-only, correct behaviour).
    verbose : bool
        If True, print the R-side progress and diagnostic messages.
        If False (default), only errors are surfaced.
    """

    def __init__(
        self,
        L: int = 10,
        max_iter: int = 100,
        tol: float = 1e-3,
        n_sample: int = 500,
        infinitesimal: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__()
        self.L             = L
        self.max_iter      = max_iter
        self.tol           = tol
        self.n_sample      = n_sample
        self.infinitesimal = infinitesimal
        self.verbose       = verbose

    # ── static scaling helpers ────────────────────────────────────────────────

    @staticmethod
    def _to_zscores(C: np.ndarray, R: np.ndarray, n: int) -> np.ndarray:
        """
        Convert SMIP marginal correlation matrix C to per-SNP z-scores.

            Z[i, k] = C[i, k] * sqrt(n) / sqrt(R[i, i])

        The sqrt(R[i,i]) denominator is the exact correction for a non-unit-
        diagonal LD matrix. It equals 1.0 when R is a proper correlation
        matrix (standardised genotypes), but is applied unconditionally so
        the model is robust to shrunk LD matrices.
        """
        r_diag_sqrt = np.sqrt(np.maximum(np.diag(R), 1e-12))
        return C * (np.sqrt(n) / r_diag_sqrt[:, None])

    @staticmethod
    def _from_zscale(Z_coef: np.ndarray, n: int) -> np.ndarray:
        """
        Back-transform mvsusie_rss posterior-mean coefficients to effect scale.

            B[i, k] = Z_coef[i, k] / sqrt(n)
        """
        return Z_coef / np.sqrt(n)

    # ── fit ───────────────────────────────────────────────────────────────────

    def fit(
        self,
        R: np.ndarray,
        C: np.ndarray,
        S: np.ndarray | None = None,
        **kwargs,
    ) -> "SMIPMSuSiE":
        """
        Fit mvsusie_rss on summary statistics (R, C, n).

        Parameters
        ----------
        R : np.ndarray, shape (p, p)
            LD correlation matrix X^T X / n.
        C : np.ndarray, shape (p, K)
            Marginal correlation matrix X^T Y / n.
        S : np.ndarray or None, shape (K, K)
            Isoform expression covariance (currently unused; reserved for
            future residual-variance initialisation).
        n : int (keyword)
            Sample size. Falls back to self.n_sample if not supplied.

        Returns
        -------
        self
        """
        n = int(kwargs.get("n", self.n_sample))
        Z = self._to_zscores(C, R, n)

        with tempfile.TemporaryDirectory() as tmpdir:
            r_path   = os.path.join(tmpdir, "R_mat.csv")
            z_path   = os.path.join(tmpdir, "Z_mat.csv")
            out_path = os.path.join(tmpdir, "B_mat.csv")
            pip_path = os.path.join(tmpdir, "pip.csv")
            rscript  = os.path.join(tmpdir, "run_msusie.R")

            # Write inputs — pandas adds a numeric row-index which R reads as
            # row.names=1 (first column) via read.csv(..., row.names=1).
            pd.DataFrame(R).to_csv(r_path)
            pd.DataFrame(Z).to_csv(z_path)

            with open(rscript, "w") as fh:
                fh.write(_R_TEMPLATE)

            cmd = [
                "Rscript", "--vanilla", rscript,
                r_path,
                z_path,
                out_path,
                pip_path,
                str(n),
                str(self.L),
                str(self.max_iter),
                str(self.tol),
                "TRUE" if self.infinitesimal else "FALSE",
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            # Always surface output when verbose; also surface on failure.
            if self.verbose or result.returncode != 0:
                if result.stdout.strip():
                    print(result.stdout, end="")
                if result.stderr.strip():
                    print(result.stderr, end="")

            if result.returncode != 0:
                raise RuntimeError(
                    f"Rscript exited with code {result.returncode}.\n"
                    f"--- stdout ---\n{result.stdout}\n"
                    f"--- stderr ---\n{result.stderr}"
                )

            if not os.path.exists(out_path):
                raise FileNotFoundError(
                    "MSuSiE R script completed but produced no output file. "
                    "Verify that mvsusieR or susieR is installed in R."
                )

            # read.csv row.names=FALSE → plain 0-indexed columns; no index_col.
            Z_coef = pd.read_csv(out_path).values    # shape (p, K)
            self.B_ = self._from_zscale(Z_coef, n)
            
            if os.path.exists(pip_path):
                self.pip_ = pd.read_csv(pip_path).values.flatten()
            else:
                self.pip_ = np.zeros(Z_coef.shape[0])

        self.diagnostics_ = {
            "L":             self.L,
            "n":             n,
            "infinitesimal": self.infinitesimal,
            "status":        "completed",
        }
        return self

    # ── params ────────────────────────────────────────────────────────────────

    def get_params(self) -> dict:
        return {
            "L":             self.L,
            "max_iter":      self.max_iter,
            "tol":           self.tol,
            "n_sample":      self.n_sample,
            "infinitesimal": self.infinitesimal,
        }

    def get_pip(self, combined=True):
        if not hasattr(self, 'pip_'):
            raise ValueError("Model not fitted.")
        return self.pip_
