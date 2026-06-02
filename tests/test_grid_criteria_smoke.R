# tests/test_grid_criteria_smoke.R
# M6 gate: every new criterion runs end-to-end through ebic_grid_search_sg_explicit
# and ebic_grid_search_mvenet without error, returns a valid p x K B, threads
# criterion_args, and (strict) is reproducible + uses the best-combo bypass.
#
# Run: Rscript tests/test_grid_criteria_smoke.R

`%||%` <- function(a, b) if (is.null(a)) b else a
.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))

fail <- 0L
ok <- function(cond, msg) {
  if (isTRUE(cond)) cat(sprintf("  PASS  %s\n", msg))
  else { cat(sprintf("  FAIL  %s\n", msg)); fail <<- fail + 1L }
}
valid_B <- function(B, p, K)
  is.matrix(B) && all(dim(B) == c(p, K)) && all(is.finite(B))

# ── Fixed data ────────────────────────────────────────────────────────────────
set.seed(20260517)
n <- 240; p <- 50; K <- 3
Xs <- scale(matrix(rbinom(n * p, 2, 0.3), n, p))
Bt <- matrix(0, p, K); cs <- sample(p, 6); Bt[cs, ] <- rnorm(6 * K, 0, .5)
Yc <- scale(Xs %*% Bt + matrix(rnorm(n * K), n, K))
R  <- crossprod(Xs) / (n - 1)
C  <- crossprod(Xs, Yc) / (n - 1)
S  <- crossprod(Yc) / (n - 1)

lg <- c(0.2, 0.05, 0.01); lr <- c(0.01, 0.001)
ca_strict <- list(n_rep = 5L, seed = 1L, ld_split = list(enabled = FALSE))

# ── 1. sg_explicit × each new criterion ───────────────────────────────────────
cat("\n[1] ebic_grid_search_sg_explicit\n")
for (cr in c("lassosum_score", "pseudo_r2_hybrid", "pseudo_r2_strict")) {
  ca <- if (cr == "lassosum_score") list(shrink = FALSE)
        else if (cr == "pseudo_r2_strict") ca_strict else list()
  g <- tryCatch(
    ebic_grid_search_sg_explicit(R, C, S, n, lambda_g_vals = lg,
      lambda_r_vals = lr, criterion = cr, criterion_args = ca,
      omega_method = "identity"),
    error = function(e) e)
  ok(!inherits(g, "error") && valid_B(g$B, p, K),
     sprintf("sg_explicit/%s -> valid %dx%d B", cr, p, K))
  if (!inherits(g, "error"))
    ok(!is.null(g$best_params) && !is.null(g$B_per_combo),
       sprintf("sg_explicit/%s -> best_params + B_per_combo present", cr))
}

# ── 2. mvenet × each new criterion ────────────────────────────────────────────
cat("\n[2] ebic_grid_search_mvenet\n")
for (cr in c("lassosum_score", "pseudo_r2_hybrid", "pseudo_r2_strict")) {
  ca <- if (cr == "lassosum_score") list(shrink = FALSE)
        else if (cr == "pseudo_r2_strict") ca_strict else list()
  g <- tryCatch(
    ebic_grid_search_mvenet(R, C, S, n, nlambda = 6,
      criterion = cr, criterion_args = ca),
    error = function(e) e)
  ok(!inherits(g, "error") && valid_B(g$B, p, K),
     sprintf("mvenet/%s -> valid %dx%d B", cr, p, K))
}

# ── 3. criterion_args actually threads (strict n_rep reproducibility) ─────────
cat("\n[3] criterion_args plumbing + grid-level strict reproducibility\n")
g1 <- ebic_grid_search_sg_explicit(R, C, S, n, lambda_g_vals = c(0.1, 0.02),
        lambda_r_vals = c(1e-3), criterion = "pseudo_r2_strict",
        criterion_args = ca_strict, omega_method = "identity")
g2 <- ebic_grid_search_sg_explicit(R, C, S, n, lambda_g_vals = c(0.1, 0.02),
        lambda_r_vals = c(1e-3), criterion = "pseudo_r2_strict",
        criterion_args = ca_strict, omega_method = "identity")
ok(identical(g1$B, g2$B) && identical(g1$best_ebic_per_combo,
                                      g2$best_ebic_per_combo),
   "strict grid reproducible across runs (same seed in criterion_args)")
g3 <- ebic_grid_search_sg_explicit(R, C, S, n, lambda_g_vals = c(0.1, 0.02),
        lambda_r_vals = c(1e-3), criterion = "pseudo_r2_strict",
        criterion_args = modifyList(ca_strict, list(seed = 999L)),
        omega_method = "identity")
ok(!identical(g1$best_ebic_per_combo, g3$best_ebic_per_combo),
   "different seed in criterion_args -> different grid scores")

# ── 4. strict uses best-combo bypass (no per-col assembly crash) ──────────────
cat("\n[4] strict best-combo bypass\n")
ok(length(g1$best_alpha_per_col) == K,
   "strict sg_explicit returns K-length best_alpha_per_col (combo labels)")
ok(is.null(g1$r2_mat) || is.matrix(g1$r2_mat),
   "strict r2_mat is NULL (per-col skipped) or a matrix — no crash")

# ── 5. real snp_ldsplit path through grid (data-driven blocks) ───────────────
cat("\n[5] strict via grid with real snp_ldsplit\n")
set.seed(9); n2 <- 360; p2 <- 90
X2 <- scale(matrix(rbinom(n2 * p2, 2, 0.3), n2, p2))
B2 <- matrix(0, p2, K); c2 <- sample(p2, 6); B2[c2, ] <- rnorm(6 * K, 0, .5)
Y2 <- scale(X2 %*% B2 + matrix(rnorm(n2 * K), n2, K))
R2 <- crossprod(X2) / (n2 - 1)
C2 <- crossprod(X2, Y2) / (n2 - 1)
S2 <- crossprod(Y2) / (n2 - 1)
gb <- tryCatch(
  ebic_grid_search_sg_explicit(R2, C2, S2, n2,
    lambda_g_vals = c(0.1, 0.03), lambda_r_vals = c(1e-3),
    criterion = "pseudo_r2_strict",
    criterion_args = list(n_rep = 4L, seed = 1L,
      ld_split = list(thr_r2 = 0.1, min_size = 10L, max_size = 30L)),
    omega_method = "identity"),
  error = function(e) e)
ok(!inherits(gb, "error") && valid_B(gb$B, p2, K),
   "strict + real snp_ldsplit through grid -> valid B")

cat(sprintf("\n%s — %d failure(s)\n",
            if (fail == 0L) "ALL PASS" else "FAILURES", fail))
quit(status = if (fail == 0L) 0L else 1L)
