# tests/test_pumas_refit.R
# M4 gate: pumas_refit / sample_C_test_block.
#   - reproducibility (same seed -> identical results)
#   - global RNG stream untouched
#   - single-block degeneracy (P P' == Sigma; ld_split disabled -> 1 block)
#   - end-to-end with fit_sparse_group
#   - failed-draw handling (-Inf when >50% draws fail)
#
# Run: Rscript tests/test_pumas_refit.R

`%||%` <- function(a, b) if (is.null(a)) b else a
.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))

fail <- 0L
ok <- function(cond, msg) {
  if (isTRUE(cond)) cat(sprintf("  PASS  %s\n", msg))
  else { cat(sprintf("  FAIL  %s\n", msg)); fail <<- fail + 1L }
}

# ── Fixtures ──────────────────────────────────────────────────────────────────
set.seed(11)
n <- 250; p <- 40; K <- 3
Xs <- scale(matrix(rbinom(n * p, 2, 0.3), n, p))
Bt <- matrix(0, p, K); cs <- sample(p, 5); Bt[cs, ] <- rnorm(5 * K, 0, .5)
Yc <- scale(Xs %*% Bt + matrix(rnorm(n * K), n, K))
R  <- crossprod(Xs) / (n - 1)
C  <- crossprod(Xs, Yc) / (n - 1)
S  <- crossprod(Yc) / (n - 1)
sg_params <- list(lambda_g = 0.02, lambda_s = 0, lambda_r = 1e-3,
                  omega_method = "identity")

# ── 1. single-block degeneracy: P P' == Sigma ────────────────────────────────
cat("\n[1] single-block sampler covariance\n")
blocks <- ld_blocks(R, list(enabled = FALSE))
ok(length(blocks) == 1L && length(blocks[[1]]) == p, "ld_split disabled -> 1 block")
n_tr <- round(0.7 * n); n_te <- n - n_tr
P_list <- .pumas_setup(R, blocks, n_te, n_tr, n)
Sigma_expect <- (n_te * n_tr / n / (n - 1)^2) * R + 1e-8 * diag(p)
PPt <- P_list[[1]] %*% t(P_list[[1]])
ok(max(abs(PPt - Sigma_expect)) < 1e-7,
   sprintf("P P' reconstructs Sigma (max abs diff %.2e)",
           max(abs(PPt - Sigma_expect))))

# ── 2. reproducibility ────────────────────────────────────────────────────────
cat("\n[2] reproducibility (same seed)\n")
a <- pumas_refit(fit_sparse_group, R, C, S, n, alpha = 0.7, n_rep = 8,
                 seed = 123L, ld_split_args = list(enabled = FALSE),
                 params = sg_params)
b <- pumas_refit(fit_sparse_group, R, C, S, n, alpha = 0.7, n_rep = 8,
                 seed = 123L, ld_split_args = list(enabled = FALSE),
                 params = sg_params)
ok(identical(a$score, b$score), "score identical across runs")
ok(identical(a$score_per_col, b$score_per_col), "score_per_col identical")
ok(identical(a$score_joint, b$score_joint), "score_joint identical")
ok(identical(a$score_k_draw_mat, b$score_k_draw_mat), "draw matrix identical")
d <- pumas_refit(fit_sparse_group, R, C, S, n, alpha = 0.7, n_rep = 8,
                 seed = 999L, ld_split_args = list(enabled = FALSE),
                 params = sg_params)
ok(!identical(a$score, d$score), "different seed -> different score")

# ── 3. global RNG stream untouched ────────────────────────────────────────────
cat("\n[3] global RNG not perturbed\n")
set.seed(2024)
pre <- runif(3)
set.seed(2024)
junk <- runif(1)                                   # advance to same point
invisible(pumas_refit(fit_sparse_group, R, C, S, n, n_rep = 5, seed = 7L,
                       ld_split_args = list(enabled = FALSE),
                       params = sg_params))
post <- runif(2)
ok(isTRUE(all.equal(c(junk, post), pre)),
   "runif sequence unaffected by pumas_refit")

# ── 4. end-to-end with fit_sparse_group ───────────────────────────────────────
cat("\n[4] end-to-end\n")
e2e <- pumas_refit(fit_sparse_group, R, C, S, n, alpha = 0.7, n_rep = 10,
                   seed = 1L, ld_split_args = list(enabled = FALSE),
                   params = sg_params)
ok(is.finite(e2e$score), "score finite")
ok(e2e$n_failed_draws == 0L, "no failed draws")
ok(is.matrix(e2e$B_final) && all(dim(e2e$B_final) == c(p, K)),
   "B_final is p x K")
ok(length(e2e$score_per_col) == K, "score_per_col length K")
ok(all(dim(e2e$score_k_draw_mat) == c(10, K)), "draw matrix n_rep x K")
ok(all(is.finite(e2e$score_per_col) & e2e$score_per_col >= 0),
   "per-col strict R2 finite & non-negative (uncapped per spec §4.3)")

# ── 5. failed-draw handling ───────────────────────────────────────────────────
cat("\n[5] all draws fail -> -Inf\n")
bad_fit <- function(R, C, S, n, ...) stop("boom")
fr <- pumas_refit(bad_fit, R, C, S, n, n_rep = 6, seed = 1L,
                  ld_split_args = list(enabled = FALSE))
ok(fr$score == -Inf, "score == -Inf when all draws fail")
ok(fr$n_failed_draws == 6L, "all 6 draws counted failed")
ok(is.null(fr$B_final), "B_final NULL on total failure")

# ── 6. ld_blocks data-driven path returns valid partition ────────────────────
cat("\n[6] ld_blocks partition validity\n")
bl <- ld_blocks(R, list(thr_r2 = 0.1, min_size = 5L, max_size = 20L))
covered <- sort(unlist(bl))
ok(identical(covered, seq_len(p)),
   sprintf("blocks partition all %d SNPs exactly (n_block=%d)", p, length(bl)))

# ── 7. eval_criterion still rejects strict (M5 wiring pending) ────────────────
cat("\n[7] eval_criterion strict guard\n")
es <- tryCatch(eval_criterion("pseudo_r2_strict", e2e$B_final, R, C, S, n),
               error = function(e) conditionMessage(e))
ok(is.character(es) && grepl("not.*implement|M5|pumas_refit", es, ignore.case = TRUE),
   "eval_criterion('pseudo_r2_strict') still guarded with pointer to M5")

cat(sprintf("\n%s — %d failure(s)\n",
            if (fail == 0L) "ALL PASS" else "FAILURES", fail))
quit(status = if (fail == 0L) 0L else 1L)
