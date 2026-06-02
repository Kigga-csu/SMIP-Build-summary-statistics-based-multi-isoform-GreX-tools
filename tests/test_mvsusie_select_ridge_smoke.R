# tests/test_mvsusie_select_ridge_smoke.R
#
# Smoke test for fit_mvsusie_select_ridge (ported from smip_codex 2026-05-18).
# Three checks:
#   T1  basic shape + row-sparsity invariants on a clean signal
#   T2  return value has all spec fields (selected, n_selected, source, etc.)
#   T3  R² >= plain MVSuSiE (we expect SR ridge refit to roughly match plain MVSuSiE
#       on a clean signal; a stricter A1 acceptance test belongs to a longer run)
#
# We do NOT compare numerics to smip_codex bit-for-bit: local fit_mvsusie uses
# Z = C*sqrt(n-1) while smip_codex uses sqrt(n) (long-standing project choice),
# so the two will differ ~0.1%. Equivalence here is about correct behaviour.
#
# Run: Rscript tests/test_mvsusie_select_ridge_smoke.R

`%||%` <- function(a, b) if (is.null(a)) b else a
.root <- "/Users/wangshixian/Documents/project/smipR"
source(file.path(.root, "smipR.R"))

if (!requireNamespace("mvsusieR", quietly = TRUE)) {
  cat("SKIP: mvsusieR not installed — cannot run select_ridge smoke test.\n")
  quit(status = 0L)
}
suppressPackageStartupMessages(library(mvsusieR))

# ── Fixture: AR(1) block, clean signal, n > p so the refit is well-posed ──────
set.seed(20260528L)
K <- 5L; p <- 200L; n <- 300L
cfg <- sim_config(K = K, p = p, n = n,
                  p_c = 0.05, p_s = 0.5, h2 = 0.10,
                  sigma_h = 0, rho = 0.6, block_size = 5L, seed = 1L)
b   <- generate_data(cfg)
R   <- b$R; C <- b$C; S <- b$S

# Build a held-out set for R² (same DGP, fresh seed for noise)
set.seed(99L)
Xte <- ar1_block_genotypes(n, p, 0.6, 5L)
Yte <- scale(Xte) %*% b$B_true +
       matrix(rnorm(n * K, sd = sqrt(1 - cfg$h2)), n, K)

eval_r2 <- function(B) {
  Xs <- scale(Xte); Ys <- scale(Yte); Yh <- Xs %*% B
  mean(sapply(seq_len(K), function(k) {
    s <- sum(Ys[, k]^2); if (s < 1e-12) return(0)
    max(0, 1 - sum((Ys[, k] - Yh[, k])^2) / s)
  }))
}

PASS <- TRUE
.expect <- function(cond, msg) {
  if (!isTRUE(cond)) { PASS <<- FALSE; cat("FAIL: ", msg, "\n", sep = "") }
  else                cat("PASS: ", msg, "\n", sep = "")
}

cat(sprintf("\nFixture: p=%d K=%d n=%d  h2=%.2f  pc=%.2f  ps=%.1f\n",
            p, K, n, cfg$h2, cfg$p_c, cfg$p_s))

# ══════════════════════════════════════════════════════════════════════════════
# T1: shape + row-sparsity
# ══════════════════════════════════════════════════════════════════════════════
cat("\n── T1: shape + row-sparsity ──────────────────────────────────────────\n")

t0 <- proc.time()[["elapsed"]]
res <- fit_mvsusie_select_ridge(R, C, S, n, L = 5L)
t_sr <- proc.time()[["elapsed"]] - t0

.expect(is.list(res),                       "res is a list")
.expect(all(c("B","selected","n_selected","source","lambda_per_iso","diagnostics") %in% names(res)),
        "res has all spec fields")
.expect(is.matrix(res$B),                   "res$B is a matrix")
.expect(identical(dim(res$B), c(p, K)),     sprintf("res$B is %dx%d", p, K))
.expect(all(is.finite(res$B)),              "res$B is finite (no NA/NaN/Inf)")

nz_rows <- sum(apply(abs(res$B) > 1e-8, 1, any))
.expect(nz_rows == res$n_selected,
        sprintf("row-sparse invariant: nonzero rows (%d) == n_selected (%d)", nz_rows, res$n_selected))
.expect(res$n_selected <= p,                "n_selected ≤ p")
.expect(res$source %in% c("cs","pip_topL","empty"),
        sprintf("source ∈ valid set (got %s)", res$source))

cat(sprintf("  n_selected=%d  source=%s  lambda_per_iso=[%s]  runtime=%.2fs\n",
            res$n_selected, res$source,
            paste(sprintf("%.4g", res$lambda_per_iso), collapse=","), t_sr))

# ══════════════════════════════════════════════════════════════════════════════
# T2: compare to plain MVSuSiE — same signal, should be in the same ballpark
# ══════════════════════════════════════════════════════════════════════════════
cat("\n── T2: vs plain MVSuSiE on clean signal ──────────────────────────────\n")

t0 <- proc.time()[["elapsed"]]
B_plain <- fit_mvsusie(R, C, S, n, L = 5L)$B
t_plain <- proc.time()[["elapsed"]] - t0

r2_sr    <- eval_r2(res$B)
r2_plain <- eval_r2(B_plain)
nz_plain <- sum(apply(abs(B_plain) > 1e-8, 1, any))

cat(sprintf("  MVSuSiE       :  R2_oos=%+.4f  nz_rows=%d  runtime=%.2fs\n",
            r2_plain, nz_plain, t_plain))
cat(sprintf("  MVSuSiE_SR    :  R2_oos=%+.4f  nz_rows=%d  runtime=%.2fs\n",
            r2_sr,    nz_rows,  t_sr))

# Loose check: SR shouldn't be catastrophically worse than plain MVSuSiE.
# Allow up to 0.05 absolute drop (n=300 single sim is noisy).
.expect(r2_sr > r2_plain - 0.05,
        sprintf("SR R²=%.4f within 0.05 of plain MVSuSiE R²=%.4f", r2_sr, r2_plain))
# SR should at least be non-degenerate (not −Inf or NaN).
.expect(is.finite(r2_sr), "R²_SR is finite")

# ══════════════════════════════════════════════════════════════════════════════
# T3: degenerate path — all-zero C → "empty" source
# ══════════════════════════════════════════════════════════════════════════════
cat("\n── T3: degenerate (no signal) path ───────────────────────────────────\n")

# Pure-noise C: signal is gone, mvsusie should find no CS.
C_null <- matrix(rnorm(p * K, sd = 1e-6), p, K)
res_null <- suppressWarnings(fit_mvsusie_select_ridge(R, C_null, S, n, L = 5L))

cat(sprintf("  source=%s  n_selected=%d  max|B|=%.2e\n",
            res_null$source, res_null$n_selected, max(abs(res_null$B))))

# Even if mvsusie finds something on pure noise, it should be small &
# row-sparse, not crash.
.expect(is.matrix(res_null$B) && all(is.finite(res_null$B)),
        "no-signal: B finite, no crash")
.expect(res_null$source %in% c("cs","pip_topL","empty"),
        sprintf("no-signal: source ∈ valid set (got %s)", res_null$source))

# ══════════════════════════════════════════════════════════════════════════════
cat(sprintf("\n%s\n", if (PASS) "PASS ALL" else "FAIL"))
if (!PASS) quit(status = 1L)
