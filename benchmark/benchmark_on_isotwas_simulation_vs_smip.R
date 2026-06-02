#!/usr/bin/env Rscript

.argv <- commandArgs(trailingOnly = TRUE)
.get <- function(flag, default) {
  i <- which(.argv == flag)
  if (length(i) && length(.argv) > i) .argv[i + 1L] else default
}
.script_path <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) return(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = FALSE))
  normalizePath(".", mustWork = FALSE)
}

N_SNPS <- as.integer(.get("--n-snps", "500"))
N_TRAIN <- as.integer(.get("--n-train", "400"))
N_TEST <- as.integer(.get("--n-test", "100"))
N_TX <- as.integer(.get("--n-tx", "5"))
P_CAUSAL <- as.numeric(.get("--p-causal", "0.01"))
PROP_SHARED <- as.numeric(.get("--prop-shared", "0.5"))
EQTL_H2 <- as.numeric(.get("--eqtl-h2", "0.05"))
EQTL_HET <- as.numeric(.get("--eqtl-nongenetic-corr", "0.10"))
RHO <- as.numeric(.get("--rho", "0.6"))
BLOCK_SIZE <- as.integer(.get("--block-size", "5"))
SEED <- as.integer(.get("--seed", "1"))
SIM_SOURCE <- .get("--sim-source", "isotwas")
OUT_FILE <- .get("--out", "benchmark_on_isotwas_simulation_vs_smip.csv")
MAYO_PATH <- .get("--mayo-path", "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt")
.script_dir <- dirname(.script_path())
.root <- if (dir.exists(file.path(.script_dir, "R"))) .script_dir else
  normalizePath(file.path(.script_dir, ".."), mustWork = FALSE)
OUT_PATH <- if (grepl("^/", OUT_FILE)) OUT_FILE else file.path(.script_dir, OUT_FILE)
if (!SIM_SOURCE %in% c("ar", "isotwas")) {
  stop("--sim-source must be one of: ar, isotwas")
}
for (.f in c("utils.R", "simulation.R", "isotwas_simulation.R", "isotwas_integration.R",
             "scoring.R", "optim.R", "models.R", "grid_search.R")) {
  source(file.path(.root, "R", .f))
}

suppressPackageStartupMessages({
  library(MOSTWAS)
  library(MixMatrix)
  library(mvnfast)
  library(data.table)
  if (requireNamespace("glmnet", quietly = TRUE)) library(glmnet)
  if (requireNamespace("susieR", quietly = TRUE)) library(susieR)
  if (requireNamespace("mvsusieR", quietly = TRUE)) library(mvsusieR)
  if (requireNamespace("glasso", quietly = TRUE)) library(glasso)
  if (requireNamespace("reticulate", quietly = TRUE)) library(reticulate)
})

evaluate_scaled_fit <- function(name, fit_res, problem, elapsed) {
  B_scaled <- fit_res$B
  B_raw <- unscale_effect_matrix(B_scaled,
                                 x_scale = problem$x_scale,
                                 y_scale = problem$y_scale)
  Y_pred <- predict_from_scaled_weights(problem$raw_test_X,
                                        B_scaled,
                                        x_center = problem$x_center,
                                        x_scale = problem$x_scale,
                                        y_center = problem$y_center,
                                        y_scale = problem$y_scale)
  data.frame(
    model = name,
    test_r2 = test_r2_mean(problem$raw_test_Y, Y_pred),
    f1 = compute_f1(problem$B_true_raw, B_raw),
    frobenius = compute_frobenius(problem$B_true_raw, B_raw),
    n_nonzero = count_nonzero_snps(B_raw),
    runtime_s = elapsed,
    stringsAsFactors = FALSE
  )
}

safe_fit <- function(name, fn) {
  t0 <- proc.time()[["elapsed"]]
  res <- tryCatch(fn(), error = function(e) {
    message(sprintf("[WARN] %s failed: %s", name, e$message))
    list(B = matrix(0, nrow = ncol(problem$train_X), ncol = ncol(problem$train_Y)))
  })
  evaluate_scaled_fit(name, res, problem, proc.time()[["elapsed"]] - t0)
}

cat(sprintf("Benchmark sim_source=%s\n", SIM_SOURCE))
if (SIM_SOURCE == "isotwas") {
  cat(sprintf("Loading Mayo SNP seeds from %s\n", MAYO_PATH))
}
problem <- make_train_test_problem(
  sim_source = SIM_SOURCE,
  n_train = N_TRAIN,
  n_test = N_TEST,
  n_snps = N_SNPS,
  n_tx = N_TX,
  p_causal = P_CAUSAL,
  prop_shared = PROP_SHARED,
  eqtl_h2 = EQTL_H2,
  eqtl_nongenetic_corr = EQTL_HET,
  rho = RHO,
  block_size = BLOCK_SIZE,
  seed = SEED,
  mayo_path = MAYO_PATH
)

rows <- list()

if (requireNamespace("glmnet", quietly = TRUE)) {
  rows[["IndivEN"]] <- safe_fit("IndivEN", function() {
    fit_indiv_glmnet(problem$train_X, problem$train_Y, seed = SEED)
  })
}

rows[["isoTWAS"]] <- safe_fit("isoTWAS", function() {
  fit_isotwas_individual(problem$train_X,
                         problem$train_Y,
                         seed = SEED,
                         nfolds = min(5L, nrow(problem$train_X)))
})

rows[["UniEN_0.100"]] <- safe_fit("UniEN_0.100", function() {
  fit_univariate_en(problem$R, problem$C, problem$S, n = problem$n,
                    lambda_l1 = 0.1, lambda_l2 = 1e-3)
})

rows[["SparseGroup"]] <- safe_fit("SparseGroup", function() {
  fit_sparse_group(problem$R, problem$C, problem$S, n = problem$n,
                   lambda_g = 0.05, lambda_s = 0.01, lambda_r = 1e-3,
                   omega_method = "identity")
})

rows[["SparseGroupDecoupled"]] <- safe_fit("SparseGroupDecoupled", function() {
  fit_sparse_group_decoupled(problem$R, problem$C, problem$S, n = problem$n,
                             lambda_g = 0.05, lambda_s = 0, lambda_r = 1e-3,
                             lambda_refine = 0.01, alpha_refine = 0.5,
                             omega_method = "identity")
})

rows[["MVEnet"]] <- safe_fit("MVEnet", function() {
  fit_mvenet(problem$R, problem$C, problem$S, n = problem$n,
             lambda_g = 0.05, lambda_r = 1e-3)
})

if (requireNamespace("glasso", quietly = TRUE)) {
  rows[["MRCE"]] <- safe_fit("MRCE", function() {
    fit_mrce(problem$R, problem$C, problem$S, n = problem$n,
             lambda_g = 0.05, lambda_s = 0.01, lambda_r = 1e-3,
             lambda_omega = 0.1)
  })
}

if (requireNamespace("susieR", quietly = TRUE)) {
  rows[["SuSiE"]] <- safe_fit("SuSiE", function() {
    fit_susie(problem$R, problem$C, problem$S, n = problem$n, L = 5L)
  })
}

if (requireNamespace("mvsusieR", quietly = TRUE)) {
  rows[["MVSuSiE"]] <- safe_fit("MVSuSiE", function() {
    fit_mvsusie(problem$R, problem$C, problem$S, n = problem$n, L = 5L)
  })

  rows[["MVSuSiE_EN"]] <- safe_fit("MVSuSiE_EN", function() {
    fit_mvsusie_en(problem$R, problem$C, problem$S, n = problem$n,
                   pip_threshold = 0.1, lambda_l1 = 0, lambda_l2 = 1e-3, L = 5L)
  })
}

if (requireNamespace("reticulate", quietly = TRUE)) {
  rows[["SuSiE_Inf"]] <- safe_fit("SuSiE_Inf", function() {
    fit_susie_inf(problem$R, problem$C, problem$S, n = problem$n, L = 10L)
  })
}

rows[["SG_explicit"]] <- safe_fit("SG_explicit", function() {
  ebic_grid_search_sg_explicit(problem$R, problem$C, problem$S, n = problem$n,
                               lambda_g_vals = c(0.3, 0.2, 0.05, 0.01, 0.002),
                               lambda_s_vals = c(0),
                               lambda_r_vals = c(0.1, 0.01, 0.001),
                               gamma = 0.5,
                               omega_method = "identity",
                               verbose = FALSE)
})

rows[["SG_decoupled"]] <- safe_fit("SG_decoupled", function() {
  ebic_grid_search_sg_decoupled(problem$R, problem$C, problem$S, n = problem$n,
                                lambda_g_vals = c(0.3, 0.2, 0.05, 0.01, 0.002),
                                lambda_s_vals = c(0),
                                lambda_r = 0.001,
                                lambda_refine_vals = c(0.2, 0.1, 0.01, 0.001),
                                alpha_refine = c(0, 0.5, 1.0),
                                gamma = 0.5,
                                omega_method = "identity",
                                verbose = FALSE)
})

res <- do.call(rbind, rows)
res$sim_source <- SIM_SOURCE
res$n_snps <- nrow(problem$B_true_raw)
res$n_train <- N_TRAIN
res$n_test <- N_TEST
res$n_tx <- N_TX
res$p_causal <- P_CAUSAL
res$prop_shared <- PROP_SHARED
res$eqtl_h2 <- EQTL_H2
res$eqtl_nongenetic_corr <- EQTL_HET
res$rho <- RHO
res$block_size <- BLOCK_SIZE
res$seed <- SEED

write.csv(res, OUT_PATH, row.names = FALSE)

print(res[, c("model", "test_r2", "f1", "frobenius", "n_nonzero", "runtime_s")], row.names = FALSE)
cat(sprintf("\nSaved benchmark results to %s\n", OUT_PATH))
