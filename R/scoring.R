# scoring.R — residual covariance, R², F1, Frobenius, EBIC
#
# All functions work directly on matrices; no class dispatch needed.
# Port of smip/objectives.py + base.py scoring + simulation.py metric helpers.

# ── Core objective ─────────────────────────────────────────────────────────────

#' Residual covariance matrix
#' Sigma_E(B) = S - C'B - B'C + B'RB
residual_covariance <- function(B, R, C, S) {
  Sigma <- S - t(C) %*% B - t(B) %*% C + t(B) %*% R %*% B
  symmetrise(Sigma)
}

#' Fixed-Omega smooth loss: 0.5 * tr{(B'RB - 2B'C) Omega} + 0.5*lambda_r*tr(B'B Omega)
loss_fixed_omega <- function(B, R, C, Omega, lambda_r = 0) {
  term1 <- t(B) %*% R %*% B - 2 * t(B) %*% C
  loss  <- 0.5 * sum(diag(term1 %*% Omega))
  if (lambda_r > 0) loss <- loss + 0.5 * lambda_r * sum(diag(t(B) %*% B %*% Omega))
  loss
}

#' Gradient of fixed-Omega loss w.r.t. B: R B Omega - C Omega + lambda_r * B Omega
grad_fixed_omega <- function(B, R, C, Omega, lambda_r = 0) {
  grad <- R %*% B %*% Omega - C %*% Omega
  if (lambda_r > 0) grad <- grad + lambda_r * B %*% Omega
  grad
}

# ── R² metrics ────────────────────────────────────────────────────────────────

#' Summary-statistics R² and adjusted R²
#' Returns a list: r2_per_trait, mean_r2, [mean_r2_adj, r2_adj_per_trait if n given]
score_summary <- function(B, R, C, S, n = NULL) {
  Sigma_E  <- residual_covariance(B, R, C, S)
  total_var <- diag(S)
  r2 <- ifelse(total_var > 1e-12,
               pmax(0, pmin(1, 1 - diag(Sigma_E) / total_var)),
               0)
  out <- list(
    r2_per_trait     = r2,
    mean_r2          = mean(r2),
    n_nonzero_snps   = sum(apply(abs(B) > 1e-8, 1, any))
  )
  if (!is.null(n) && n > 2) {
    df_k  <- colSums(abs(B) > 1e-8)              # nonzero predictors per isoform
    denom <- pmax(1L, n - df_k - 1L)              # n - p_k - 1, floor at 1
    r2_adj <- pmax(0, pmin(1, 1 - (1 - r2) * (n - 1) / denom))
    out$r2_adj_per_trait <- r2_adj
    out$mean_r2_adj      <- mean(r2_adj)
  }
  out
}

# ── F1: element-wise support recovery ─────────────────────────────────────────

compute_f1 <- function(B_true, B_est, tol = 1e-5) {
  true_nz <- abs(B_true) > tol
  est_nz  <- abs(B_est)  > tol
  tp <- sum( true_nz &  est_nz)
  fp <- sum(!true_nz &  est_nz)
  fn <- sum( true_nz & !est_nz)
  if (tp == 0) return(0)
  prec   <- tp / (tp + fp)
  recall <- tp / (tp + fn)
  2 * prec * recall / (prec + recall)
}

# ── Relative Frobenius error ‖B_est − B_true‖_F / ‖B_true‖_F ────────────────

compute_frobenius <- function(B_true, B_est) {
  denom <- norm(B_true, "F")
  if (denom < 1e-10) return(norm(B_est, "F"))
  norm(B_est - B_true, "F") / denom
}

# ── Shared helper: Sigma_E eigendecomposition + df (used by ebic_score) ───────
#
# Returns status="non_psd_sigma_e" when Sigma_E loses PSD.
# Callers should return Inf EBIC in that case — do NOT clamp eigenvalues to
# 1e-12, which creates a fake log-likelihood ≈ -27.6 per dim that silently
# beats any legitimate sparse solution.

.sigma_e_and_df <- function(B, R, C, S, df_method = "element",
                             tol = 1e-8, psd_tol = 1e-10) {
  K <- ncol(B)
  Sigma_E <- residual_covariance(B, R, C, S)
  ev <- eigen(Sigma_E, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) <= psd_tol)
    return(list(Sigma_E = Sigma_E, log_det = NA_real_,
                df = NA_integer_, df_per_col = rep(NA_integer_, K),
                status = "non_psd_sigma_e"))
  nz_rows <- sum(apply(abs(B) > tol, 1, any))
  if (df_method == "row") {
    df <- nz_rows * K
    df_per_col <- rep(nz_rows, K)
  } else {
    df <- sum(abs(B) > tol)
    df_per_col <- colSums(abs(B) > tol)
  }
  list(Sigma_E = Sigma_E, log_det = sum(log(ev)),
       df = df, df_per_col = df_per_col, status = "ok")
}

# ── EBIC (multivariate Gaussian, summary-statistics form) ─────────────────────
#
#  EBIC(B) = n * log|Sigma_E(B)| + log(n) * df + 2 * gamma * log(p*K) * df
#  df counted by df_method: 'element' = nonzero entries; 'row' = active rows × K
#  Returns status="non_psd_sigma_e" + ebic=Inf when Sigma_E is not PSD.

ebic_score <- function(B, R, C, S, n, gamma = 1.0, df_method = "element",
                        criterion = c("ebic", "bic", "aic"), psd_tol = 1e-10) {
  criterion <- match.arg(criterion)
  p <- nrow(B); K <- ncol(B)
  s <- .sigma_e_and_df(B, R, C, S, df_method, psd_tol = psd_tol)
  if (s$status != "ok")
    return(list(ebic = Inf, mean_r2 = NA_real_, df = NA_integer_,
                log_det = NA_real_, status = s$status))

  ic <- n * s$log_det + switch(criterion,
    "ebic" = log(n) * s$df + 2 * gamma * log(p * K) * s$df,
    "bic"  = log(n) * s$df,
    "aic"  = 2 * s$df
  )

  total_var <- diag(S)
  r2 <- ifelse(total_var > 1e-12,
               pmax(0, pmin(1, 1 - diag(s$Sigma_E) / total_var)), 0)

  list(ebic = ic, mean_r2 = mean(r2), df = s$df, log_det = s$log_det,
       status = "ok")
}
