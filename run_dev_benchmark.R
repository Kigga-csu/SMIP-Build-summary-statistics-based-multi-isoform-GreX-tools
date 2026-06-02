#!/usr/bin/env Rscript
# run_dev_benchmark.R — dev-mode benchmark for smipR
#
# Usage:
#   Rscript run_dev_benchmark.R            # fixed lambdas (fast)
#   Rscript run_dev_benchmark.R --tune     # EBIC-tuned lambdas
#   Rscript run_dev_benchmark.R --susie    # include SuSiE / MVSuSiE
#
# All smipR source files are sourced automatically; no package install needed.

args <- commandArgs(trailingOnly = TRUE)
USE_TUNE  <- "--tune"  %in% args
USE_SUSIE <- "--susie" %in% args

# ── Source all smipR modules ──────────────────────────────────────────────────

smip_dir <- tryCatch(
  file.path(dirname(normalizePath(sys.frame(0)$ofile)), "R"),
  error = function(e) "R"
)
if (!dir.exists(smip_dir)) smip_dir <- "R"

for (f in c("utils.R", "simulation.R", "scoring.R",
            "optim.R", "models.R", "grid_search.R", "benchmark.R")) {
  source(file.path(smip_dir, f))
}

cat("smipR loaded.\n")

# ── Required packages ─────────────────────────────────────────────────────────

pkgs_required <- c("glasso")
pkgs_optional <- c("susieR", "mvsusieR")

for (pkg in pkgs_required) {
  if (!requireNamespace(pkg, quietly = TRUE))
    stop(sprintf("Required package '%s' not found. Install with: install.packages('%s')", pkg, pkg))
}

has_susie   <- requireNamespace("susieR",   quietly = TRUE)
has_mvsusie <- requireNamespace("mvsusieR", quietly = TRUE)

if (USE_SUSIE && !has_susie)
  stop("--susie flag given but susieR is not installed.")

# ── Fixed-lambda model list ───────────────────────────────────────────────────

make_models_fixed <- function(n, K) {
  lambda_r <- 0.01

  models <- list(
    UniEN = list(
      fn     = fit_univariate_en,
      params = list(lambda_l1 = 0.02, lambda_l2 = 1e-3)
    ),
    SparseGroup = list(
      fn     = fit_sparse_group,
      params = list(lambda_g = 0.05, lambda_s = 0.01, lambda_r = lambda_r)
    ),
    MVEnet = list(
      fn     = fit_mvenet,
      params = list(lambda_g = 0.05, lambda_r = lambda_r)
    ),
    MRCE = list(
      fn     = fit_mrce,
      params = list(lambda_g = 0.05, lambda_s = 0.01,
                    lambda_r = lambda_r, lambda_omega = 0.1)
    )
  )

  if (USE_SUSIE && has_susie) {
    models$SuSiE <- list(
      fn     = fit_susie,
      params = list(L = 5)
    )
  }
  if (USE_SUSIE && has_mvsusie) {
    models$MVSuSiE <- list(
      fn     = fit_mvsusie,
      params = list(L = 5, infinitesimal = FALSE)
    )
  }

  models
}

# ── EBIC-tuned wrappers ───────────────────────────────────────────────────────

make_models_tuned <- function() {
  list(
    UniEN_tuned = list(
      fn = function(R, C, S, n, ...) {
        res <- ebic_grid_search_univariate(R, C, S, n, nlambda = 30, verbose = FALSE)
        list(B = res$B)
      },
      params = list()
    ),
    SG_tuned = list(
      fn = function(R, C, S, n, ...) {
        res <- ebic_grid_search_sg(R, C, S, n, nlambda = 20, n_mixes = 3, verbose = FALSE)
        list(B = res$B)
      },
      params = list()
    ),
    MVEnet_tuned = list(
      fn = function(R, C, S, n, ...) {
        res <- ebic_grid_search_mvenet(R, C, S, n, nlambda = 30, verbose = FALSE)
        list(B = res$B)
      },
      params = list()
    ),
    MRCE_tuned = list(
      fn = function(R, C, S, n, ...) {
        res <- ebic_grid_search_mrce(R, C, S, n, nlambda = 15, n_mixes = 2, verbose = FALSE)
        list(B = res$B)
      },
      params = list()
    )
  )
}

# ── Scenario D (dev mode) ─────────────────────────────────────────────────────

cat("\n"); hr("Scenario D — dev mode (2 configs × 2 reps)")

configs <- scenario_D_configs(K = 5, dev_mode = TRUE)
cat(sprintf("Running %d configs\n\n", length(configs)))

# Build model list from first config (n=500, K=5 for warm defaults)
models <- make_models_fixed(n = 500, K = 5)
if (USE_TUNE) models <- c(models, make_models_tuned())

t_start <- proc.time()["elapsed"]
results  <- run_benchmark_configs(configs, models, n_rep = 2, verbose = TRUE)
elapsed  <- proc.time()["elapsed"] - t_start

cat(sprintf("\nTotal wall time: %.1f s\n", elapsed))

# ── Global aggregate ──────────────────────────────────────────────────────────

cat("\n"); hr("Global aggregate (all configs)")
agg_global <- aggregate(
  cbind(mean_r2, mean_r2_adj, f1, frobenius, n_nonzero, runtime_s) ~ model,
  data = results, FUN = mean, na.action = na.pass
)
summarise_results(agg_global, "All Configs")

# ── Stratified by p_s ─────────────────────────────────────────────────────────

for (ps in sort(unique(results$p_s))) {
  sub <- results[results$p_s == ps, ]
  agg <- aggregate(
    cbind(mean_r2, mean_r2_adj, f1, frobenius, n_nonzero, runtime_s) ~ model,
    data = sub, FUN = mean, na.action = na.pass
  )
  summarise_results(agg, sprintf("p_s = %.1f", ps))
}

# ── Save results ──────────────────────────────────────────────────────────────

out_file <- "smipR_dev_results.csv"
write.csv(results, out_file, row.names = FALSE)
cat(sprintf("\nResults saved to: %s\n", out_file))
