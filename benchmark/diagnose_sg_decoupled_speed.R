#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  source("R/utils.R")
  source("R/scoring.R")
  source("R/optim.R")
  source("R/models.R")
  source("R/simulation.R")
})

dir.create("test_result", showWarnings = FALSE, recursive = TRUE)

args <- commandArgs(trailingOnly = TRUE)
p <- if (length(args) >= 1) as.integer(args[[1]]) else 500L
n <- if (length(args) >= 2) as.integer(args[[2]]) else 500L
seed <- if (length(args) >= 3) as.integer(args[[3]]) else 1000L

cfg <- sim_config(
  K = 5, p = p, n = n,
  p_c = 0.01, p_s = 1.0,
  h2 = 0.05, sigma_h = 0.0,
  rho = 0.6, block_size = 5,
  seed = seed
)
bundle <- generate_data(cfg)
R <- bundle$R
C <- bundle$C
S <- bundle$S
K <- ncol(C)

lambda_g_vals <- c(0.3, 0.2, 0.05, 0.01, 0.002)
lambda_s_vals <- c(0)
lambda_r <- 0.001
lambda_refine_vals <- c(0.2, 0.1, 0.01, 0.001)
alpha_refine <- c(0, 0.5, 1.0)
gamma <- 0.5
Omega <- diag(K)

grid <- expand.grid(
  lambda_g = lambda_g_vals,
  lambda_s = lambda_s_vals,
  lambda_refine = lambda_refine_vals,
  alpha = alpha_refine,
  stringsAsFactors = FALSE
)

time_it <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, elapsed = proc.time()[["elapsed"]] - t0)
}

cat(sprintf(
  "[R] SG_decoupled timing: n=%d p=%d K=%d combos=%d stage1=%d\n",
  n, p, K, nrow(grid), length(lambda_g_vals) * length(lambda_s_vals)
))

s1_cache <- list()
s1_rows <- list()

for (lg in lambda_g_vals) {
  for (ls in lambda_s_vals) {
    key <- paste0(lg, "_", ls)
    timing <- time_it(
      fit_sparse_group(
        R, C, S, n,
        lambda_g = lg,
        lambda_s = ls,
        lambda_r = lambda_r,
        Omega = Omega,
        omega_method = "identity"
      )
    )
    B1 <- timing$value$B
    active <- which(apply(abs(B1) > 1e-8, 1, any))
    s1_cache[[key]] <- list(active = active, B1 = B1)
    s1_rows[[length(s1_rows) + 1L]] <- data.frame(
      engine = "R",
      p = p,
      n = n,
      seed = seed,
      lambda_g = lg,
      lambda_s = ls,
      lambda_r = lambda_r,
      active = length(active),
      seconds = timing$elapsed,
      iterations = timing$value$diagnostics$iterations,
      converged = timing$value$diagnostics$converged
    )
    cat(sprintf(
      "[R] stage1 lg=%g ls=%g active=%d time=%.3fs iter=%d\n",
      lg, ls, length(active), timing$elapsed,
      timing$value$diagnostics$iterations
    ))
  }
}

candidate_rows <- vector("list", nrow(grid))
best_ebic <- Inf
best_i <- NA_integer_

for (i in seq_len(nrow(grid))) {
  key <- paste0(grid$lambda_g[i], "_", grid$lambda_s[i])
  active <- s1_cache[[key]]$active
  B2 <- matrix(0, p, K)

  stage2_elapsed <- 0
  if (length(active) > 0L) {
    R_act <- R[active, active, drop = FALSE]
    C_act <- C[active, , drop = FALSE]
    ll1 <- grid$lambda_refine[i] * grid$alpha[i]
    ll2 <- grid$lambda_refine[i] * (1 - grid$alpha[i])
    stage2_t <- time_it({
      if (ll1 == 0) {
        B2_act <- tryCatch(
          solve(R_act + ll2 * diag(length(active)), C_act),
          error = function(e) {
            B_fallback <- matrix(0, length(active), K)
            for (k in seq_len(K)) {
              B_fallback[, k] <- fit_elastic_net_col(
                R_act, C_act[, k],
                lambda_l1 = ll1,
                lambda_l2 = ll2,
                max_iter = 1000,
                tol = 1e-6
              )
            }
            B_fallback
          }
        )
      } else {
        B2_act <- matrix(0, length(active), K)
        for (k in seq_len(K)) {
          B2_act[, k] <- fit_elastic_net_col(
            R_act, C_act[, k],
            lambda_l1 = ll1,
            lambda_l2 = ll2,
            max_iter = 1000,
            tol = 1e-6
          )
        }
      }
      B2_act
    })
    stage2_elapsed <- stage2_t$elapsed
    B2[active, ] <- stage2_t$value
  }

  ebic_t <- time_it(ebic_score(B2, R, C, S, n, gamma = gamma))
  ebic_val <- ebic_t$value$ebic
  if (is.finite(ebic_val) && ebic_val < best_ebic) {
    best_ebic <- ebic_val
    best_i <- i
  }

  candidate_rows[[i]] <- data.frame(
    engine = "R",
    p = p,
    n = n,
    seed = seed,
    lambda_g = grid$lambda_g[i],
    lambda_s = grid$lambda_s[i],
    lambda_r = lambda_r,
    lambda_refine = grid$lambda_refine[i],
    alpha = grid$alpha[i],
    ll1 = grid$lambda_refine[i] * grid$alpha[i],
    ll2 = grid$lambda_refine[i] * (1 - grid$alpha[i]),
    active = length(active),
    stage2_seconds = stage2_elapsed,
    ebic_seconds = ebic_t$elapsed,
    ebic = ebic_val,
    mean_r2 = ebic_t$value$mean_r2,
    nonzero_rows = sum(apply(abs(B2) > 1e-8, 1, any))
  )
}

s1_df <- do.call(rbind, s1_rows)
cand_df <- do.call(rbind, candidate_rows)

write.csv(s1_df, "test_result/sg_decoupled_speed_R_stage1.csv", row.names = FALSE)
write.csv(cand_df, "test_result/sg_decoupled_speed_R_candidates.csv", row.names = FALSE)
write.csv(R, "test_result/sg_decoupled_speed_R_matrix.csv", row.names = FALSE)
write.csv(C, "test_result/sg_decoupled_speed_C_matrix.csv", row.names = FALSE)
write.csv(S, "test_result/sg_decoupled_speed_S_matrix.csv", row.names = FALSE)

cat(sprintf(
  "[R] done. stage1_total=%.3fs stage2_total=%.3fs ebic_total=%.3fs total=%.3fs best_i=%s best_ebic=%.3f\n",
  sum(s1_df$seconds),
  sum(cand_df$stage2_seconds),
  sum(cand_df$ebic_seconds),
  sum(s1_df$seconds) + sum(cand_df$stage2_seconds) + sum(cand_df$ebic_seconds),
  as.character(best_i),
  best_ebic
))
