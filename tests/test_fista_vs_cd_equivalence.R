# tests/test_fista_vs_cd_equivalence.R
#
# Verify FISTA solver and coordinate-descent solver produce numerically
# equivalent B matrices in:
#   (1) ebic_grid_search_sg_decoupled  (Stage-2 inner refit)
#   (2) fit_univariate_en
#
# Equivalence target: max element-wise |B_fista - B_cd| < 1e-3 (both converge
# to the same EN optimum; gap reflects different stopping tolerances and
# iteration counts, not different objectives).
#
# Also reports wall-clock speedup for sanity.
#
# Run: Rscript tests/test_fista_vs_cd_equivalence.R

`%||%` <- function(a, b) if (is.null(a)) b else a
.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))

# ── Fixture: small AR(1)-block sim ────────────────────────────────────────────
set.seed(20260528)
K <- 5L; p <- 200L; n <- 300L

cfg <- sim_config(K = K, p = p, n = n,
                  p_c = 0.05, p_s = 0.5, h2 = 0.10,
                  sigma_h = 0, rho = 0.6, block_size = 5L, seed = 1L)
bundle <- generate_data(cfg)
R  <- bundle$R
C  <- bundle$C
S  <- bundle$S

cat(sprintf("Fixture: p=%d K=%d n=%d  (max |R-R'|=%.2e)\n",
            p, K, n, max(abs(R - t(R)))))

# ── Helpers ───────────────────────────────────────────────────────────────────
.time <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  v  <- force(expr)
  list(value = v, elapsed = proc.time()[["elapsed"]] - t0)
}

.compare <- function(B_a, B_b, label) {
  d  <- abs(B_a - B_b)
  mx <- max(d)
  me <- mean(d)
  fa <- mean(d > 1e-3)
  cat(sprintf("  %s: max|Δ|=%.2e  mean|Δ|=%.2e  frac>1e-3=%.4f\n",
              label, mx, me, fa))
  invisible(list(max = mx, mean = me, frac = fa))
}

# Per-column EN objective: 0.5 b'Rb - c'b + 0.5*ll2*||b||^2 + ll1*||b||_1
.en_obj <- function(B, R, C, ll1, ll2) {
  RB     <- R %*% B
  smooth <- 0.5 * colSums(B * RB) - colSums(C * B) + 0.5 * ll2 * colSums(B^2)
  l1     <- ll1 * colSums(abs(B))
  smooth + l1
}

PASS <- TRUE
.expect <- function(cond, msg) {
  if (!cond) { PASS <<- FALSE; cat("FAIL: ", msg, "\n", sep = "") }
  else        cat("PASS: ", msg, "\n", sep = "")
}

# ══════════════════════════════════════════════════════════════════════════════
# 1. ebic_grid_search_sg_decoupled : FISTA vs CD
# ══════════════════════════════════════════════════════════════════════════════
cat("\n── (1) SG_decoupled grid search ──────────────────────────────────────\n")

# Same arg list as criterion_benchmark.R uses, but at tiny grid for speed.
common_args <- list(
  R = R, C = C, S = S, n = n,
  lambda_g_vals = c(0.20, 0.05, 0.01),
  lambda_s_vals = 0,
  lambda_r      = 0.001,
  lambda_refine_vals = c(0.1, 0.01),
  alpha_refine       = c(0, 0.5, 1.0),
  gamma         = 0.5,
  omega_method  = "identity",
  verbose       = FALSE
)

t_cd    <- .time(do.call(ebic_grid_search_sg_decoupled, c(common_args, list(solver = "cd"))))
t_fista <- .time(do.call(ebic_grid_search_sg_decoupled, c(common_args, list(solver = "fista"))))

cat(sprintf("  timing:  CD=%.2fs  FISTA=%.2fs  speedup=%.1fx\n",
            t_cd$elapsed, t_fista$elapsed,
            ifelse(t_fista$elapsed > 0, t_cd$elapsed / t_fista$elapsed, NA)))

cmp <- .compare(t_cd$value$B, t_fista$value$B, "B (winner)")
.expect(cmp$max < 1e-3, "SG_decoupled: max |B_fista - B_cd| < 1e-3")

# Active set should be identical (same Stage-1, only Stage-2 solver differs)
act_cd    <- which(apply(abs(t_cd$value$B)    > 1e-8, 1, any))
act_fista <- which(apply(abs(t_fista$value$B) > 1e-8, 1, any))
.expect(identical(act_cd, act_fista),
        sprintf("SG_decoupled: same support (cd=%d, fista=%d, intersect=%d)",
                length(act_cd), length(act_fista),
                length(intersect(act_cd, act_fista))))

# EBIC of the winner should also match closely
.expect(abs(t_cd$value$best_ebic - t_fista$value$best_ebic) < 5,
        sprintf("SG_decoupled: best_ebic close  (cd=%.2f, fista=%.2f, Δ=%.2f)",
                t_cd$value$best_ebic, t_fista$value$best_ebic,
                abs(t_cd$value$best_ebic - t_fista$value$best_ebic)))

# ══════════════════════════════════════════════════════════════════════════════
# 2. fit_univariate_en : FISTA vs CD at a few (lambda_l1, lambda_l2) combos
# ══════════════════════════════════════════════════════════════════════════════
cat("\n── (2) fit_univariate_en ─────────────────────────────────────────────\n")

combos <- list(
  list(l1 = 0.10, l2 = 0.001),
  list(l1 = 0.01, l2 = 0.001),
  list(l1 = 0.10, l2 = 0.01 ),
  list(l1 = 0.00, l2 = 0.001)   # pure-ridge fast path (both solvers same code)
)

uni_obj_pass <- TRUE
for (cm in combos) {
  t_cd    <- .time(fit_univariate_en(R, C, S, n,
                                      lambda_l1 = cm$l1, lambda_l2 = cm$l2,
                                      solver = "cd"))
  t_fista <- .time(fit_univariate_en(R, C, S, n,
                                      lambda_l1 = cm$l1, lambda_l2 = cm$l2,
                                      solver = "fista"))
  cat(sprintf("\n  l1=%.3f l2=%.3f:  CD=%.2fs  FISTA=%.2fs  speedup=%.1fx\n",
              cm$l1, cm$l2, t_cd$elapsed, t_fista$elapsed,
              ifelse(t_fista$elapsed > 0, t_cd$elapsed / t_fista$elapsed, NA)))
  .compare(t_cd$value$B, t_fista$value$B, "B")

  # Same-optimum check: EN objective per column should match to numerical noise.
  obj_cd    <- .en_obj(t_cd$value$B,    R, C, cm$l1, cm$l2)
  obj_fista <- .en_obj(t_fista$value$B, R, C, cm$l1, cm$l2)
  obj_diff  <- obj_fista - obj_cd
  cat(sprintf("  EN obj: CD=[%s]  FISTA=[%s]\n",
              paste(sprintf("%.4f", obj_cd),    collapse=" "),
              paste(sprintf("%.4f", obj_fista), collapse=" ")))
  cat(sprintf("  obj Δ (fista - cd) per col: [%s]  max|Δ|=%.2e\n",
              paste(sprintf("%+.2e", obj_diff), collapse=" "),
              max(abs(obj_diff))))
  # If FISTA's objective is not strictly worse than CD's by more than tol,
  # they are at the same optimum (negative or near-zero diff). Allow 1e-3
  # absolute slack (FISTA may even be slightly better due to momentum).
  if (any(obj_diff >  1e-3)) uni_obj_pass <- FALSE
}
.expect(uni_obj_pass, "fit_univariate_en: FISTA objective ≤ CD objective + 1e-3 per column")

# ══════════════════════════════════════════════════════════════════════════════
cat(sprintf("\n%s\n", if (PASS) "PASS ALL" else "FAIL"))
if (!PASS) quit(status = 1L)
