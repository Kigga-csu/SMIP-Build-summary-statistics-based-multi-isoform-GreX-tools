#!/usr/bin/env Rscript
# install_r_packages.R
#
# Run this ONCE after `conda env create -f environment.yml` to install
# R packages that are not available on conda-forge.
#
# Usage:
#   conda activate smip
#   Rscript install_r_packages.R

options(repos = c(CRAN = "https://cloud.r-project.org"))

install_gh <- function(repo, ...) {
  pkg <- basename(repo)
  if (requireNamespace(pkg, quietly = TRUE)) {
    cat(sprintf("[SKIP]  %-20s already installed (%s)\n",
                pkg, packageVersion(pkg)))
    return(invisible(NULL))
  }
  cat(sprintf("[INSTALL] %s from GitHub ...\n", repo))
  remotes::install_github(repo, upgrade = "never", ...)
  ok <- requireNamespace(pkg, quietly = TRUE)
  cat(sprintf("  -> %-20s %s\n", pkg,
              if (ok) paste0("OK (", packageVersion(pkg), ")") else "FAILED"))
}

cat("=== SMIP R package installer ===\n\n")

# ── 1. mr.ash.alpha (stephenslab) ─────────────────────────────────────────────
# Requires Fortran; should compile cleanly with conda-forge gfortran.
install_gh("stephenslab/mr.ash.alpha")

# ── 2. mvsusieR (stephenslab) ─────────────────────────────────────────────────
# Multivariate SuSiE-RSS; depends on mashr + mr.ash.alpha.
install_gh("stephenslab/mvsusieR")

# ── 3. isoTWAS (bhattacharya-a-bt) ───────────────────────────────────────────
# isoform-level TWAS; the underlying simulation DGP mirrors its conventions.
install_gh("bhattacharya-a-bt/isoTWAS")

# ── 4. Verify all packages load ───────────────────────────────────────────────
cat("\n=== Load verification ===\n")
pkgs <- c("susieR", "mashr", "mr.ash.alpha", "mvsusieR", "isoTWAS")
for (p in pkgs) {
  ok <- requireNamespace(p, quietly = TRUE)
  ver <- if (ok) as.character(packageVersion(p)) else "---"
  cat(sprintf("  %-20s %s\n", p, if (ok) paste0("OK  (", ver, ")") else "MISSING"))
}
