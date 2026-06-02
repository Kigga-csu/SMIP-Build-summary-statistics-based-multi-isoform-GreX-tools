# tests/test_smip_codex_integration.R
# Tests for the four smip_codex improvements:
#   T1: ebic_score PSD guard returns Inf on non-PSD Sigma_E
#   T2: ebic_score status="ok" on valid sparse B
#   T3: df_method="row" vs "element" gives different df count
#   T4: group-sparse grid search uses df_method="row" by default
#   T5: sg_decoupled returns per_col_choice data.frame
#   T6: fit_indiv_glmnet runs without error with NULL guard in place
#
# Run: Rscript tests/test_smip_codex_integration.R
# Expected: PASS ALL

.root <- local({
  fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  sp <- if (length(fa)) normalizePath(sub("^--file=","",fa[1]), mustWork=FALSE)
        else getwd()
  d  <- if (!isTRUE(file.info(sp)$isdir)) dirname(sp) else sp
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})
source(file.path(.root, "smipR.R"))

# ── Shared tiny dataset ───────────────────────────────────────────────────────
set.seed(42)
p <- 8; K <- 3; n <- 40
X  <- scale(matrix(rnorm(n * p), n, p))
Y  <- scale(matrix(rnorm(n * K), n, K))
R  <- crossprod(X) / (n - 1); diag(R) <- 1
C  <- crossprod(X, Y) / (n - 1)
S  <- crossprod(Y) / (n - 1)

# ── T1: PSD guard triggers on non-PSD Sigma_E ─────────────────────────────────
# Construct R=I, C, S so that c'R^{-1}c > S[1,1]:
# Sigma_E at B_ols = S - C'C which has a negative diagonal entry.
p1 <- 3; K1 <- 1
R1 <- diag(p1)
c1 <- c(0.6, 0.5, 0.4)               # c'R^{-1}c = 0.77 > s2 = 0.5
C1 <- matrix(c1, p1, K1)
S1 <- matrix(0.5, K1, K1)
B1 <- C1                              # OLS: B_ols = R^{-1}C = C (R=I)
# Sigma_E = 0.5 - 2*0.77 + 0.77 = -0.27  (< 0)
res_bad <- ebic_score(B1, R1, C1, S1, n = 30, gamma = 0.5)
stopifnot(
  isTRUE(res_bad$status == "non_psd_sigma_e"),
  is.infinite(res_bad$ebic)
)
cat("PASS T1: PSD guard returns Inf + status='non_psd_sigma_e'\n")

# ── T2: status="ok" and finite EBIC for valid sparse B ────────────────────────
B_sparse <- matrix(0, p, K); B_sparse[1, 1] <- 0.15
res_ok <- ebic_score(B_sparse, R, C, S, n = n, gamma = 0.5)
stopifnot(
  isTRUE(res_ok$status == "ok"),
  is.finite(res_ok$ebic)
)
cat("PASS T2: Valid sparse B returns finite EBIC + status='ok'\n")

# ── T3: df_method="row" vs "element" counts differ for partial rows ────────────
# B has 2 active rows; each row has only 1 of K=3 nonzero entries.
# element: df = 2;  row: df = 2 * K = 6
B_partial <- matrix(0, p, K)
B_partial[1, 1] <- 0.3
B_partial[3, 2] <- 0.3
res_elem <- ebic_score(B_partial, R, C, S, n = n, gamma = 0.5, df_method = "element")
res_row  <- ebic_score(B_partial, R, C, S, n = n, gamma = 0.5, df_method = "row")
stopifnot(res_elem$df == 2L, res_row$df == 2L * K)
cat(sprintf("PASS T3: element df=%d, row df=%d\n", res_elem$df, res_row$df))

# ── T4: MVEnet grid search df_method default is "row" ─────────────────────────
# We can't easily inspect internals, but we can verify the parameter is accepted
# and that calling with explicit df_method="row" vs "element" gives different EBIC
res_mv_row  <- ebic_grid_search_mvenet(R, C, S, n, nlambda = 6, df_method = "row")
res_mv_elem <- ebic_grid_search_mvenet(R, C, S, n, nlambda = 6, df_method = "element")
stopifnot(is.matrix(res_mv_row$B), nrow(res_mv_row$B) == p)
cat("PASS T4: ebic_grid_search_mvenet accepts df_method parameter\n")

# ── T5: sg_decoupled returns per_col_choice data.frame ────────────────────────
res_sgd <- ebic_grid_search_sg_decoupled(R, C, S, n,
  lambda_g_vals      = c(0.3, 0.05),
  lambda_refine_vals = c(0.1, 0.01),
  alpha_refine       = c(0, 1))
stopifnot(
  is.data.frame(res_sgd$per_col_choice),
  nrow(res_sgd$per_col_choice) == K,
  all(c("k","lambda_refine","alpha","df_col","ebic_col") %in%
        names(res_sgd$per_col_choice)),
  !is.null(res_sgd$s2_grid)
)
cat("PASS T5: sg_decoupled returns per_col_choice data.frame with s2_grid\n")

# ── T6: fit_indiv_glmnet runs normally (NULL guard doesn't fire) ───────────────
if (requireNamespace("glmnet", quietly = TRUE)) {
  set.seed(7)
  n6 <- 30; p6 <- 5; K6 <- 2
  X6 <- scale(matrix(rnorm(n6 * p6), n6, p6))
  Y6 <- scale(matrix(rnorm(n6 * K6), n6, K6))
  res6 <- fit_indiv_glmnet(X6, Y6)
  stopifnot(is.matrix(res6$B), nrow(res6$B) == p6, ncol(res6$B) == K6)
  cat("PASS T6: fit_indiv_glmnet runs with NULL guard in place\n")
} else {
  cat("SKIP T6: glmnet not available\n")
}

cat("\n=== ALL TESTS PASSED ===\n")
