# test_pshare0.R
# Empirical probe: does mgaussian group lasso degrade vs. univariate at p_share=0?
#
# Design
# ------
# n=300, p=200 SNPs, K=4 isoforms, n_causal=8 (2 per isoform, non-overlapping)
# p_share=0: each causal SNP affects exactly ONE isoform.
# h2=0.15 per isoform.
#
# We fit:
#   (A) glmnet(family='mgaussian', alpha ∈ {0,0.5,1}) — the isoTWAS reference
#   (B) smipR fit_univariate_en via ebic_grid_search_univariate
#   (C) smipR fit_mvenet via ebic_grid_search_mvenet
#
# Metrics reported per isoform:
#   R²_pred (out-of-sample on held-out 100 samples)
#   F1 (element-wise support recovery against true B)
#   Mixed-row count (nonzero in >1 column for group lasso)
#   Coefficient bleed (L1 mass in wrong columns)

set.seed(2024)
source("/Users/wangshixian/Documents/project/smipR/smipR.R")

# ── Simulation parameters ──────────────────────────────────────────────────────
n_train  <- 300
n_test   <- 100
n_total  <- n_train + n_test
p        <- 200
K        <- 4
n_causal_per_iso <- 2    # 2 causal SNPs per isoform, non-overlapping
h2       <- 0.15

# ── Generate data ──────────────────────────────────────────────────────────────
X_full <- matrix(rbinom(n_total * p, 2, 0.3), n_total, p)
X_full <- scale(X_full)   # mean-0, sd-1
colnames(X_full) <- paste0("SNP", seq_len(p))

# True B: each causal SNP affects exactly one isoform
B_true <- matrix(0, p, K)
causal_snps <- sample(p, K * n_causal_per_iso, replace = FALSE)
# Assign non-overlapping blocks
for (k in seq_len(K)) {
  idx <- causal_snps[((k-1)*n_causal_per_iso + 1):(k*n_causal_per_iso)]
  B_true[idx, k] <- rnorm(n_causal_per_iso, 0, 1)
  # Rescale so that Var(XB[:,k]) = h2 (approximately)
  xb_var <- var(X_full[, idx, drop=FALSE] %*% B_true[idx, k])
  if (xb_var > 1e-8) B_true[idx, k] <- B_true[idx, k] * sqrt(h2 / xb_var)
}

# Expression = genetic component + noise
XB   <- X_full %*% B_true
E    <- matrix(rnorm(n_total * K, 0, sqrt(1 - h2)), n_total, K)
Y_full <- XB + E
colnames(Y_full) <- paste0("Iso", seq_len(K))

# Train/test split
X_tr <- X_full[1:n_train, ];  Y_tr <- Y_full[1:n_train, ]
X_te <- X_full[(n_train+1):n_total, ]; Y_te <- Y_full[(n_train+1):n_total, ]

# ── Summary statistics (train set) ────────────────────────────────────────────
n  <- n_train
R  <- crossprod(X_tr) / n
C  <- crossprod(X_tr, Y_tr) / n
S  <- crossprod(Y_tr) / n

# ── Helper: out-of-sample R² per column ───────────────────────────────────────
oos_r2 <- function(B_hat) {
  Yhat <- X_te %*% B_hat
  sapply(seq_len(K), function(k) {
    ss_res <- sum((Y_te[, k] - Yhat[, k])^2)
    ss_tot <- sum((Y_te[, k] - mean(Y_te[, k]))^2)
    max(0, 1 - ss_res / ss_tot)
  })
}

# ── Helper: mixed-row count and coefficient bleed ─────────────────────────────
mixed_row_stats <- function(B_hat, tol = 1e-5) {
  nonzero <- abs(B_hat) > tol
  active_rows   <- which(rowSums(nonzero) > 0)
  mixed_rows    <- sum(rowSums(nonzero[active_rows, , drop=FALSE]) > 1)
  # bleed: L1 mass in wrong columns (where true B is 0 but est nonzero)
  wrong_mass <- sum(abs(B_hat[!as.logical(B_true != 0)]))
  list(active = length(active_rows), mixed = mixed_rows, bleed = wrong_mass)
}

# ── A) glmnet mgaussian ────────────────────────────────────────────────────────
cat("\n=== A) glmnet mgaussian (isoTWAS reference) ===\n")
library(glmnet)

fit_cv <- function(alpha_val) {
  cv.glmnet(x = X_tr, y = Y_tr, family = "mgaussian",
            alpha = alpha_val, nfolds = 5,
            standardize = FALSE, intercept = TRUE, keep = TRUE)
}

cv0 <- fit_cv(0);   cv5 <- fit_cv(0.5);   cv1 <- fit_cv(1)

coef_to_B <- function(cv_fit) {
  cfs <- coef(cv_fit, s = "lambda.min")
  do.call(cbind, lapply(cfs, function(m) as.numeric(m)[-1]))
}
B_mg0 <- coef_to_B(cv0)
B_mg5 <- coef_to_B(cv5)
B_mg1 <- coef_to_B(cv1)

r2_mg0 <- oos_r2(B_mg0)
r2_mg5 <- oos_r2(B_mg5)
r2_mg1 <- oos_r2(B_mg1)

# Per-isoform best alpha (mirror isoTWAS lines 145-150, using OOS R²)
# (isoTWAS uses holdout pred from keep=T; here we use OOS test set)
r2_mat <- rbind("alpha=0" = r2_mg0, "alpha=0.5" = r2_mg5, "alpha=1" = r2_mg1)
best_alpha_per_col <- apply(r2_mat, 2, which.max)
B_mg_best <- B_mg0
for (k in seq_len(K)) {
  B_mg_best[, k] <- list(B_mg0, B_mg5, B_mg1)[[best_alpha_per_col[k]]][, k]
}
r2_mg_best <- oos_r2(B_mg_best)

cat("OOS R² per isoform:\n")
cat(sprintf("  alpha=0  : %s\n", paste(round(r2_mg0, 3), collapse = "  ")))
cat(sprintf("  alpha=0.5: %s\n", paste(round(r2_mg5, 3), collapse = "  ")))
cat(sprintf("  alpha=1  : %s\n", paste(round(r2_mg1, 3), collapse = "  ")))
cat(sprintf("  per-col best: %s\n", paste(round(r2_mg_best, 3), collapse = "  ")))
cat(sprintf("Best alpha chosen: %s\n",
            paste(c("0","0.5","1")[best_alpha_per_col], collapse = "  ")))

# Mixed-row stats for group lasso (alpha=1)
ms1 <- mixed_row_stats(B_mg1)
cat(sprintf("\nalpha=1 mixed-row stats: active=%d  mixed=%d  coeff_bleed=%.4f\n",
            ms1$active, ms1$mixed, ms1$bleed))
ms5 <- mixed_row_stats(B_mg5)
cat(sprintf("alpha=0.5 mixed-row stats: active=%d  mixed=%d  coeff_bleed=%.4f\n",
            ms5$active, ms5$mixed, ms5$bleed))

# F1 support recovery
f1_mg1 <- compute_f1(B_true, B_mg1)
f1_mg5 <- compute_f1(B_true, B_mg5)
f1_mg0 <- compute_f1(B_true, B_mg0)
cat(sprintf("F1 (support recovery): alpha=0:%.3f  alpha=0.5:%.3f  alpha=1:%.3f\n",
            f1_mg0, f1_mg5, f1_mg1))

# ── B) smipR univariate EN ─────────────────────────────────────────────────────
cat("\n=== B) smipR ebic_grid_search_univariate ===\n")
res_uni <- ebic_grid_search_univariate(R, C, S, n = n_train)
r2_uni  <- oos_r2(res_uni$B)
f1_uni  <- compute_f1(B_true, res_uni$B)
cat(sprintf("OOS R²: %s\n", paste(round(r2_uni, 3), collapse = "  ")))
cat(sprintf("F1 (support recovery): %.3f\n", f1_uni))
ms_uni <- mixed_row_stats(res_uni$B)
cat(sprintf("Mixed-row stats: active=%d  mixed=%d  coeff_bleed=%.4f\n",
            ms_uni$active, ms_uni$mixed, ms_uni$bleed))

# ── C) smipR MVEnet (group lasso + ridge) ─────────────────────────────────────
cat("\n=== C) smipR ebic_grid_search_mvenet ===\n")
res_mv <- ebic_grid_search_mvenet(R, C, S, n = n_train)
r2_mv  <- oos_r2(res_mv$B)
f1_mv  <- compute_f1(B_true, res_mv$B)
cat(sprintf("OOS R²: %s\n", paste(round(r2_mv, 3), collapse = "  ")))
cat(sprintf("F1 (support recovery): %.3f\n", f1_mv))
cat(sprintf("Best alpha per col: %s\n", paste(res_mv$best_alpha_per_col, collapse = "  ")))
ms_mv <- mixed_row_stats(res_mv$B)
cat(sprintf("Mixed-row stats: active=%d  mixed=%d  coeff_bleed=%.4f\n",
            ms_mv$active, ms_mv$mixed, ms_mv$bleed))

# ── Summary table ─────────────────────────────────────────────────────────────
cat("\n=== SUMMARY (mean OOS R² across K isoforms) ===\n")
cat(sprintf("  glmnet alpha=0 (ridge)       : %.4f\n", mean(r2_mg0)))
cat(sprintf("  glmnet alpha=0.5             : %.4f\n", mean(r2_mg5)))
cat(sprintf("  glmnet alpha=1 (group lasso) : %.4f\n", mean(r2_mg1)))
cat(sprintf("  glmnet per-col best          : %.4f\n", mean(r2_mg_best)))
cat(sprintf("  smipR univariate EN          : %.4f\n", mean(r2_uni)))
cat(sprintf("  smipR MVEnet                 : %.4f\n", mean(r2_mv)))

cat("\n=== True B structure ===\n")
causal_rows <- which(rowSums(abs(B_true) > 1e-8) > 0)
cat(sprintf("Causal SNPs: %s\n", paste(causal_rows, collapse = ", ")))
cat("B_true[causal rows,]:\n")
print(round(B_true[causal_rows, ], 4))

cat("\n=== B_mg1 (alpha=1) at causal rows ===\n")
print(round(B_mg1[causal_rows, ], 4))

cat("\n=== B_uni at causal rows ===\n")
print(round(res_uni$B[causal_rows, ], 4))
