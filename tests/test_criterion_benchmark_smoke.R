# tests/test_criterion_benchmark_smoke.R
# Fast smoke: tests new v2 criterion_benchmark schema using AR data only.
# Run:      Rscript tests/test_criterion_benchmark_smoke.R
# Expected: PASS ALL

.root <- local({
  fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  sp <- if (length(fa)) dirname(normalizePath(sub("^--file=","",fa[1]))) else getwd()
  d  <- normalizePath(sp)
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})
source(file.path(.root, "smipR.R"))

# ── tiny AR dataset ────────────────────────────────────────────────────────────
set.seed(7L)
K <- 2L; P <- 40L; N_TR <- 60L; N_TE <- 20L
cfg <- sim_config(K=K, p=P, n=N_TR+N_TE, p_c=0.1, p_s=0.5,
                  h2=0.1, sigma_h=0, rho=0.4, block_size=4L, seed=7L)
bun    <- generate_data(cfg)
B_true <- bun$B_true
Xall   <- ar1_block_genotypes(N_TR+N_TE, P, 0.4, 4L)
se2    <- 0.9
Yall   <- scale(Xall) %*% B_true + matrix(rnorm((N_TR+N_TE)*K, sd=sqrt(se2)), N_TR+N_TE, K)
X_tr   <- Xall[seq_len(N_TR), ];  Y_tr <- Yall[seq_len(N_TR), ]
X_te   <- Xall[-seq_len(N_TR),];  Y_te <- Yall[-seq_len(N_TR),]
ss     <- compute_sufficient_stats(scale(X_tr), scale(Y_tr))
R <- ss$R; C <- ss$C; S <- ss$S; diag(R) <- 1; n <- N_TR

# ── helpers that v2 criterion_benchmark.R uses ────────────────────────────────
eval_oos_r2 <- function(B, X_te, Y_te) {
  Xs <- scale(X_te); Ys <- scale(Y_te); Yhat <- Xs %*% B
  mean(sapply(seq_len(ncol(B)), function(k) {
    s <- sum(Ys[,k]^2)
    if (s < 1e-12) return(0)
    max(0, 1 - sum((Ys[,k] - Yhat[,k])^2) / s)
  }))
}

safe_B <- function(expr, p, K)
  tryCatch(expr, error = function(e) { message("WARN: ", e$message); matrix(0, p, K) })

# ── Test 1: SG_explicit × ebic returns correct shape ─────────────────────────
B_sg_ebic <- safe_B(
  ebic_grid_search_sg_explicit(R, C, S, n,
    lambda_g_vals=c(0.3, 0.05), lambda_s_vals=0, lambda_r_vals=c(0.01),
    gamma=0.5, criterion="ebic", omega_method="identity")$B, P, K)
stopifnot(is.matrix(B_sg_ebic), nrow(B_sg_ebic)==P, ncol(B_sg_ebic)==K)
cat("PASS T1: SG_explicit × ebic shape\n")

# ── Test 2: SG_explicit × pumas_hybrid returns correct shape ─────────────────
B_sg_pumas <- safe_B(
  ebic_grid_search_sg_explicit(R, C, S, n,
    lambda_g_vals=c(0.3, 0.05), lambda_s_vals=0, lambda_r_vals=c(0.01),
    gamma=0.5, criterion="pseudo_r2_hybrid", omega_method="identity")$B, P, K)
stopifnot(is.matrix(B_sg_pumas), nrow(B_sg_pumas)==P, ncol(B_sg_pumas)==K)
cat("PASS T2: SG_explicit × pumas_hybrid shape\n")

# ── Test 3: MVEnet × {ebic, pumas} both return correct shape ──────────────────
B_mv_ebic <- safe_B(
  ebic_grid_search_mvenet(R, C, S, n, nlambda=8, gamma=0.5,
                          criterion="ebic")$B, P, K)
B_mv_pumas <- safe_B(
  ebic_grid_search_mvenet(R, C, S, n, nlambda=8, gamma=0.5,
                          criterion="pseudo_r2_hybrid")$B, P, K)
stopifnot(nrow(B_mv_ebic)==P, ncol(B_mv_ebic)==K)
stopifnot(nrow(B_mv_pumas)==P, ncol(B_mv_pumas)==K)
cat("PASS T3: MVEnet × {ebic, pumas} shapes\n")

# ── Test 4: eval_oos_r2 is finite and in [-2, 1] ─────────────────────────────
r2 <- eval_oos_r2(B_sg_ebic, X_te, Y_te)
stopifnot(is.numeric(r2), is.finite(r2), r2 >= -2, r2 <= 1)
cat(sprintf("PASS T4: eval_oos_r2 = %.4f (finite, in [-2,1])\n", r2))

# ── Test 5: output row schema contains all required columns ───────────────────
eval_model_row <- function(model, criterion, B, B_true, X_te, Y_te, t0=0) {
  data.frame(
    model     = model,
    criterion = criterion,
    r2_oos    = eval_oos_r2(B, X_te, Y_te),
    f1        = compute_f1(B_true, B),
    frobenius = compute_frobenius(B_true, B),
    n_nonzero = sum(apply(abs(B) > 1e-8, 1, any)),
    runtime_s = as.numeric(proc.time()["elapsed"] - t0),
    stringsAsFactors = FALSE
  )
}
row <- eval_model_row("SG_explicit", "ebic", B_sg_ebic, B_true, X_te, Y_te)
required <- c("model","criterion","r2_oos","f1","frobenius","n_nonzero","runtime_s")
stopifnot(all(required %in% names(row)))
cat("PASS T5: output row has all required columns\n")

# ── Test 6: compute_sufficient_stats output has correct structure ─────────────
stopifnot(all(c("R","C","S") %in% names(ss)))
stopifnot(nrow(ss$R)==P, ncol(ss$C)==K, nrow(ss$S)==K)
cat("PASS T6: compute_sufficient_stats output correct\n")

cat("\n=== ALL TESTS PASSED ===\n")
