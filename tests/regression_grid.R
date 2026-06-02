# tests/regression_grid.R
# M5 byte-identical regression harness.
#
# Runs every grid-search entry point with criterion="ebic"|"bic"|"aic" on a
# fixed deterministic (R,C,S) and digests the full result objects.
#
#   Rscript tests/regression_grid.R baseline   # capture (pre-M5) -> RDS
#   Rscript tests/regression_grid.R check      # compare to baseline RDS
#
# Gate: `check` must report byte-identical for the ebic path.

`%||%` <- function(a, b) if (is.null(a)) b else a
.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))
mode <- (commandArgs(trailingOnly = TRUE)[1] %||% "check")
base_rds <- file.path(.root, "tests", "regression_grid_baseline.rds")

# ── Fixed deterministic data ──────────────────────────────────────────────────
set.seed(20260516)
n <- 220; p <- 45; K <- 3
Xs <- scale(matrix(rbinom(n * p, 2, 0.3), n, p))
Bt <- matrix(0, p, K); cs <- sample(p, 6); Bt[cs, ] <- rnorm(6 * K, 0, .5)
Yc <- scale(Xs %*% Bt + matrix(rnorm(n * K), n, K))
R  <- crossprod(Xs) / (n - 1)
C  <- crossprod(Xs, Yc) / (n - 1)
S  <- crossprod(Yc) / (n - 1)

run_all <- function(crit) {
  set.seed(1)  # some fitters may use RNG; pin it
  list(
    univariate = if (crit == "ebic")
      ebic_grid_search_univariate(R, C, S, n, nlambda = 12) else NULL,
    sg = ebic_grid_search_sg(R, C, S, n, nlambda = 8, n_mixes = 2,
                             criterion = crit),
    mvenet = ebic_grid_search_mvenet(R, C, S, n, nlambda = 8,
                                     criterion = crit),
    sg_explicit = ebic_grid_search_sg_explicit(R, C, S, n,
                    lambda_g_vals = c(0.2, 0.05, 0.01),
                    lambda_r_vals = c(0.01, 0.001),
                    criterion = crit, omega_method = "identity"),
    mrce = ebic_grid_search_mrce(R, C, S, n, nlambda = 6, n_mixes = 2,
                                 criterion = crit),
    sg_dec = if (crit == "ebic")
      ebic_grid_search_sg_decoupled(R, C, S, n,
        lambda_g_vals = c(0.2, 0.05), lambda_refine_vals = c(0.1, 0.01),
        alpha_refine = c(0, 1), omega_method = "identity") else NULL
  )
}

results <- list(ebic = run_all("ebic"),
                bic  = run_all("bic"),
                aic  = run_all("aic"))

if (mode == "baseline") {
  saveRDS(results, base_rds)
  cat("Baseline written:", base_rds, "\n")
  quit(status = 0L)
}

# check
if (!file.exists(base_rds)) {
  cat("FAIL  no baseline RDS — run 'Rscript tests/regression_grid.R baseline' ",
      "on pre-M5 code first\n")
  quit(status = 1L)
}
base <- readRDS(base_rds)

fail <- 0L
for (crit in names(base)) {
  for (mdl in names(base[[crit]])) {
    b <- base[[crit]][[mdl]]; r <- results[[crit]][[mdl]]
    if (is.null(b) && is.null(r)) next
    same <- isTRUE(all.equal(b, r, tolerance = 0))   # exact
    if (same) cat(sprintf("  PASS  %s/%s byte-identical\n", crit, mdl))
    else { cat(sprintf("  FAIL  %s/%s DIFFERS\n", crit, mdl)); fail <- fail + 1L }
  }
}
cat(sprintf("\n%s — %d diff(s)\n",
            if (fail == 0L) "ALL IDENTICAL" else "REGRESSION", fail))
quit(status = if (fail == 0L) 0L else 1L)
