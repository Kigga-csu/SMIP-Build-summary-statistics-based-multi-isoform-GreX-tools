# tests/test_pseudo_validation.R
# M2 gate: lassosum_score(shrink=FALSE) == lassosum's pseudovalidationR()
#          formula for R = X'X/(n-1), fixed seed.
# M3 gate: pseudo_r2_hybrid OLS sanity (== in-sample R²) + null model.
#
# Run: Rscript tests/test_pseudo_validation.R

`%||%` <- function(a, b) if (is.null(a)) b else a
.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))

fail <- 0L
ok <- function(cond, msg) {
  if (isTRUE(cond)) cat(sprintf("  PASS  %s\n", msg))
  else { cat(sprintf("  FAIL  %s\n", msg)); fail <<- fail + 1L }
}

# Reference: lassosum R/pseudovalidationR.R lines 29-34 (verbatim formula)
ref_pseudovalidationR <- function(geno, beta, cor) {
  X    <- scale(geno) / sqrt(nrow(geno) - 1)
  bXy  <- as.vector(crossprod(beta, cor))
  Xb   <- X %*% beta
  bXXb <- as.vector(colSums(Xb^2))
  as.vector(bXy / sqrt(bXXb))
}

# ── Fixtures (fixed seed) ─────────────────────────────────────────────────────
set.seed(7)
n <- 300; p <- 50; K <- 3
geno <- matrix(rbinom(n * p, 2, 0.3), n, p)
Xs   <- scale(geno)
R    <- crossprod(Xs) / (n - 1)              # == X'X for X = scale(geno)/sqrt(n-1)
Btrue <- matrix(0, p, K); cs <- sample(p, 6); Btrue[cs, ] <- rnorm(6 * K, 0, .5)
Yc   <- scale(Xs %*% Btrue + matrix(rnorm(n * K), n, K))
C    <- crossprod(Xs, Yc) / (n - 1)
S    <- crossprod(Yc) / (n - 1)

B <- matrix(0, p, K); B[cs, ] <- rnorm(6 * K, 0, .3)   # candidate weights

# ── M2: lassosum equivalence ──────────────────────────────────────────────────
cat("\n[M2] lassosum_score(shrink=FALSE) vs pseudovalidationR formula\n")
ls <- lassosum_score(B, R, C, S, n, shrink = FALSE)
for (k in seq_len(K)) {
  ref_k <- ref_pseudovalidationR(geno, B[, k, drop = FALSE], C[, k])
  ok(isTRUE(all.equal(ls$per_col[k], ref_k, tolerance = 1e-9)),
     sprintf("col %d: per_col == ref (%.8g)", k, ref_k))
}
ok(isTRUE(all.equal(ls$per_col_mean, mean(ls$per_col))), "per_col_mean == mean(per_col)")
ok(isTRUE(all.equal(ls$joint, sum(ls$per_col))),         "joint == sum(per_col)")

# null model -> 0
lsn <- lassosum_score(matrix(0, p, K), R, C, S, n, shrink = FALSE)
ok(all(lsn$per_col == 0) && lsn$per_col_mean == 0, "null model -> all zero")

# ── M3: pseudo_r2_hybrid OLS sanity + null ────────────────────────────────────
cat("\n[M3] pseudo_r2_hybrid OLS sanity\n")
B_ols <- solve(R + 1e-8 * diag(p)) %*% C
ph    <- pseudo_r2_hybrid(B_ols, R, C, S)
SigE  <- residual_covariance(B_ols, R, C, S)
r2_insample <- pmax(0, pmin(1, 1 - diag(SigE) / diag(S)))
for (k in seq_len(K)) {
  ok(abs(ph$per_col[k] - r2_insample[k]) < 1e-3,
     sprintf("col %d: hybrid R² (%.5f) == in-sample R² (%.5f)",
             k, ph$per_col[k], r2_insample[k]))
}
ok(all(ph$per_col >= 0 & ph$per_col <= 1), "per_col in [0,1]")
ok(is.finite(ph$joint) && ph$joint >= 0,   "joint finite & non-negative")

cat("\n[M3] pseudo_r2_hybrid null model\n")
phn <- pseudo_r2_hybrid(matrix(0, p, K), R, C, S)
ok(all(phn$per_col == 0), "null per_col all 0")
ok(phn$per_col_mean == 0, "null per_col_mean == 0")
ok(phn$joint == 0,        "null joint == 0")

# ── M3: monotone signal sanity ────────────────────────────────────────────────
cat("\n[M3] hybrid rewards true signal over noise\n")
B_noise <- matrix(rnorm(p * K, 0, 1e-3), p, K)
ph_true  <- pseudo_r2_hybrid(Btrue, R, C, S)$per_col_mean
ph_noise <- pseudo_r2_hybrid(B_noise, R, C, S)$per_col_mean
ok(ph_true > ph_noise,
   sprintf("true-B hybrid (%.4f) > noise-B hybrid (%.4f)", ph_true, ph_noise))

# ── eval_criterion integration ────────────────────────────────────────────────
cat("\n[integration] eval_criterion ss dispatch\n")
ec_ls <- eval_criterion("lassosum_score", B, R, C, S, n, args = list(shrink = FALSE))
ok(isTRUE(all.equal(ec_ls$score, ls$per_col_mean)), "eval_criterion lassosum scalar == per_col_mean")
ok(isTRUE(all.equal(ec_ls$aux$joint, ls$joint)),    "eval_criterion lassosum aux$joint == joint")
ec_lp <- eval_criterion("lassosum_score", B, R, C, S, n,
                        args = list(shrink = FALSE), mode = "per_col")
ok(length(ec_lp$score) == K && isTRUE(all.equal(ec_lp$score, ls$per_col)),
   "eval_criterion lassosum per_col == per_col vector")
ec_ph <- eval_criterion("pseudo_r2_hybrid", B_ols, R, C, S, n)
ok(isTRUE(all.equal(ec_ph$score, ph$per_col_mean)), "eval_criterion hybrid scalar == per_col_mean")

cat(sprintf("\n%s — %d failure(s)\n",
            if (fail == 0L) "ALL PASS" else "FAILURES", fail))
quit(status = if (fail == 0L) 0L else 1L)
