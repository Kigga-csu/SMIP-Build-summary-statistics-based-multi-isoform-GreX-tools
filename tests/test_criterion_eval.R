# tests/test_criterion_eval.R
# M1 gate: criterion registry equivalence.
#
# Asserts eval_criterion("ebic"|"bic"|"aic", ...) is numerically identical to
# the existing ebic_score(...) for both `score` and `df`, plus null-model and
# direction sanity. ss-group criteria (lassosum_score, pseudo_r2_*) must error
# cleanly as not-yet-implemented (M2-M4).
#
# Run: Rscript tests/test_criterion_eval.R

`%||%` <- function(a, b) if (is.null(a)) b else a

.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))

# ── Fixtures ──────────────────────────────────────────────────────────────────
set.seed(42)
p <- 60; K <- 4; n <- 200
X  <- scale(matrix(rbinom(n * p, 2, 0.3), n, p))
Btrue <- matrix(0, p, K)
cs <- sample(p, 8)
Btrue[cs, ] <- rnorm(length(cs) * K, 0, 0.4)
Y  <- scale(X %*% Btrue + matrix(rnorm(n * K), n, K))
R  <- crossprod(X) / n
C  <- crossprod(X, Y) / n
S  <- crossprod(Y) / n

# A few candidate Bs spanning sparse → dense → null
B_sparse <- matrix(0, p, K); B_sparse[cs, ] <- 0.3
B_dense  <- matrix(rnorm(p * K, 0, 0.05), p, K)
B_null   <- matrix(0, p, K)
cands    <- list(sparse = B_sparse, dense = B_dense, null = B_null)

fail <- 0L
ok <- function(cond, msg) {
  if (isTRUE(cond)) {
    cat(sprintf("  PASS  %s\n", msg))
  } else {
    cat(sprintf("  FAIL  %s\n", msg)); fail <<- fail + 1L
  }
}

# ── 1. Scalar equivalence to ebic_score for ic group ──────────────────────────
cat("\n[1] eval_criterion vs ebic_score — scalar score & df\n")
for (crit in c("ebic", "bic", "aic")) {
  for (g in c(0, 0.5, 1.0)) {
    for (nm in names(cands)) {
      B  <- cands[[nm]]
      es <- ebic_score(B, R, C, S, n, gamma = g, criterion = crit)
      ec <- eval_criterion(crit, B, R, C, S, n, args = list(gamma = g))
      ok(isTRUE(all.equal(ec$score, es$ebic)),
         sprintf("%s g=%.1f %-6s score == ebic_score$ebic (%.6g)", crit, g, nm, es$ebic))
      ok(identical(ec$df, es$df),
         sprintf("%s g=%.1f %-6s df == ebic_score$df (%d)", crit, g, nm, es$df))
    }
  }
}

# ── 2. aux carries mean_r2 and direction ──────────────────────────────────────
cat("\n[2] aux fields\n")
ec <- eval_criterion("ebic", B_sparse, R, C, S, n, args = list(gamma = 0.5))
es <- ebic_score(B_sparse, R, C, S, n, gamma = 0.5)
ok(isTRUE(all.equal(ec$aux$mean_r2, es$mean_r2)), "aux$mean_r2 == ebic_score$mean_r2")
ok(identical(ec$aux$direction, "min"), "ic group direction == 'min'")

# ── 3. criterion_direction registry ───────────────────────────────────────────
cat("\n[3] criterion_direction\n")
ok(criterion_direction("ebic") == "min", "ebic -> min")
ok(criterion_direction("bic")  == "min", "bic -> min")
ok(criterion_direction("aic")  == "min", "aic -> min")
ok(criterion_direction("lassosum_score")   == "max", "lassosum_score -> max")
ok(criterion_direction("pseudo_r2_hybrid") == "max", "pseudo_r2_hybrid -> max")
ok(criterion_direction("pseudo_r2_strict") == "max", "pseudo_r2_strict -> max")

# ── 4. null model: ic score finite, df == 0 ───────────────────────────────────
cat("\n[4] null model\n")
ecn <- eval_criterion("bic", B_null, R, C, S, n)
ok(is.finite(ecn$score), "null-model bic score finite")
ok(ecn$df == 0L, "null-model df == 0")

# ── 5. unknown criterion errors; only pseudo_r2_strict not-yet-implemented ────
cat("\n[5] error paths\n")
ok(inherits(tryCatch(eval_criterion("nope", B_sparse, R, C, S, n),
                      error = function(e) e), "error"),
   "unknown criterion errors")
e <- tryCatch(eval_criterion("pseudo_r2_strict", B_sparse, R, C, S, n),
              error = function(e) conditionMessage(e))
ok(is.character(e) && grepl("not.*implement|M4", e, ignore.case = TRUE),
   "pseudo_r2_strict errors as not-yet-implemented (M4)")
# M2/M3 now wired: must NOT error, score finite, direction = max
for (crit in c("lassosum_score", "pseudo_r2_hybrid")) {
  ecs <- tryCatch(eval_criterion(crit, B_sparse, R, C, S, n,
                                 args = list(shrink = FALSE)),
                  error = function(e) e)
  ok(!inherits(ecs, "error") && is.finite(ecs$score) &&
       ecs$aux$direction == "max",
     sprintf("%s wired (finite score, direction=max)", crit))
}

# ── 6. per_col mode for ic returns K-vector matching .per_col formula ──────────
cat("\n[6] per_col mode (ic)\n")
pc <- eval_criterion("ebic", B_sparse, R, C, S, n,
                     args = list(gamma = 0.5), mode = "per_col")
ok(length(pc$score) == K, "per_col score length == K")
SigE   <- residual_covariance(B_sparse, R, C, S)
sig2_k <- diag(SigE)
df_k   <- colSums(abs(B_sparse) > 1e-8)
pen    <- log(n) + 2 * 0.5 * log(p)
expect <- n * log(sig2_k) + pen * df_k
ok(isTRUE(all.equal(as.numeric(pc$score), as.numeric(expect))),
   "per_col ebic == n*log(sig2_k) + (log n + 2g log p)*df_k")

cat(sprintf("\n%s — %d failure(s)\n",
            if (fail == 0L) "ALL PASS" else "FAILURES", fail))
quit(status = if (fail == 0L) 0L else 1L)
