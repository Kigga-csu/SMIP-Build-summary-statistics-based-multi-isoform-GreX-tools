# models.R — all SMIP model fit functions
#
# Every function follows the same interface:
#   fit_<model>(R, C, S = NULL, n = NULL, ...)  →  list(B, diagnostics)
# where B is the p×K estimated effect matrix on the C (Pearson-r) scale.
#
# This file covers:
#   1. Univariate elastic net      (fit_univariate_en)
#   2. SparseGroup                 (fit_sparse_group)
#   3. MVEnet                      (fit_mvenet)
#   4. MRCE                        (fit_mrce)
#   5. SuSiE-RSS                   (fit_susie)
#   6. MVSuSiE-RSS                 (fit_mvsusie)
#   7. SuSiE-Inf (Python susieinf) (fit_susie_inf)  — requires reticulate

# ══════════════════════════════════════════════════════════════════════════════
# 1. Univariate elastic net
# ══════════════════════════════════════════════════════════════════════════════
#
# Coordinate descent for: min_b  0.5*b'Rb - b'c + lambda_l1*||b||_1 + 0.5*lambda_l2*||b||_2^2
# Applied independently per isoform (column of C).

fit_elastic_net_col <- function(R, c_col, lambda_l1, lambda_l2,
                                max_iter = 1000, tol = 1e-6) {
  p      <- length(c_col)
  b      <- numeric(p)
  R_diag <- diag(R)
  denom  <- R_diag + lambda_l2
  r      <- c_col          # residual r = c - R %*% b; starts at c when b = 0

  for (iter in seq_len(max_iter)) {
    b_old <- b
    for (j in seq_len(p)) {
      z_j   <- r[j] + R_diag[j] * b[j]   # partial residual for coordinate j
      b_new <- soft_threshold(z_j, lambda_l1) / denom[j]
      delta <- b_new - b[j]
      if (abs(delta) > 1e-14) {
        r    <- r - R[, j] * delta         # O(p) BLAS update; skipped when delta≈0
        b[j] <- b_new
      }
    }
    if (max(abs(b - b_old)) < tol) break
  }
  b
}

fit_univariate_en <- function(R, C, S = NULL, n = NULL,
                               lambda_l1 = 0.01, lambda_l2 = 0.001,
                               solver = c("fista", "cd"), ...) {
  solver <- match.arg(solver)
  p <- nrow(C); K <- ncol(C)
  if (lambda_l1 == 0) {
    # Pure-ridge fast path: identical for both solvers.
    B <- solve(R + lambda_l2 * diag(p), C)
  } else if (solver == "fista") {
    # Vectorized: one FISTA over K columns; Omega=I_K makes the smooth part
    # column-separable, lambda_g=0 disables the group prox, leaving
    # element-wise soft-threshold = K independent lasso/EN problems.
    B <- tryCatch(
      fit_sparse_group_fista(R, C, diag(K),
                              lambda_g = 0, lambda_s = lambda_l1,
                              lambda_r = lambda_l2)$B,
      error = function(e) {
        tmp <- matrix(0, p, K)
        for (k in seq_len(K))
          tmp[, k] <- fit_elastic_net_col(R, C[, k], lambda_l1, lambda_l2)
        tmp
      }
    )
  } else {
    # Legacy: K serial coordinate-descent column fits. Kept for A/B parity.
    B <- matrix(0, p, K)
    for (k in seq_len(K))
      B[, k] <- fit_elastic_net_col(R, C[, k], lambda_l1, lambda_l2)
  }
  list(B = B, diagnostics = list(lambda_l1 = lambda_l1, lambda_l2 = lambda_l2,
                                 solver = solver))
}

# ══════════════════════════════════════════════════════════════════════════════
# 2. SparseGroup
# ══════════════════════════════════════════════════════════════════════════════

fit_sparse_group <- function(R, C, S = NULL, n = NULL,
                              lambda_g = 0.01, lambda_s = 0.001, lambda_r = 0.001,
                              max_iter = 5000, tol = 1e-6,
                              Omega = NULL, warm_start = NULL,
                              omega_method = c("shrink_invert", "identity"), ...) {
  omega_method <- match.arg(omega_method)
  if (is.null(Omega)) {
    Omega <- if (omega_method == "identity" || is.null(S)) {
      diag(ncol(C))
    } else {
      Sigma <- shrink_covariance(S, method = if (!is.null(n)) "oas" else "diagonal", n = n)
      safe_inverse_psd(Sigma)
    }
  }
  res <- fit_sparse_group_fista(R, C, Omega, lambda_g, lambda_s, lambda_r,
                                 max_iter, tol, warm_start)
  res$diagnostics$n <- n
  res
}

# ══════════════════════════════════════════════════════════════════════════════
# 2b. SparseGroup — two-stage decoupled (single-combo fitter, no internal EBIC)
# ══════════════════════════════════════════════════════════════════════════════
#
# Given fixed (lambda_g, lambda_refine, alpha_refine):
#   Stage 1: SGL selects active SNP rows.
#   Stage 2: Elastic net on active set with ll1 = lambda_refine*alpha,
#            ll2 = lambda_refine*(1-alpha). Returns B directly.
# EBIC is evaluated ONCE at the caller (ebic_grid_search_sg_decoupled),
# which sweeps the full joint grid and selects the winner.

fit_sparse_group_decoupled <- function(R, C, S = NULL, n = NULL,
                                        lambda_g      = 0.05,
                                        lambda_s      = 0,
                                        lambda_r      = 0.001,
                                        lambda_refine = 0.01,
                                        alpha_refine  = 0.5,
                                        max_iter = 5000, tol = 1e-6,
                                        Omega = NULL,
                                        omega_method = c("shrink_invert", "identity"), ...) {
  omega_method <- match.arg(omega_method)
  # Stage 1: group lasso selects active SNP rows.
  res1   <- fit_sparse_group(R, C, S, n,
                              lambda_g = lambda_g, lambda_s = lambda_s,
                              lambda_r = lambda_r, max_iter = max_iter,
                              tol = tol, Omega = Omega,
                              omega_method = omega_method)
  B1     <- res1$B
  p      <- nrow(B1); K <- ncol(B1)
  active <- which(apply(abs(B1) > 1e-8, 1, any))

  if (length(active) == 0L)
    return(list(B = matrix(0, p, K),
                diagnostics = list(n_active = 0L)))

  R_act <- R[active, active, drop = FALSE]
  C_act <- C[active,       , drop = FALSE]
  n_act <- length(active)

  # Stage 2: elastic net with single (lambda_refine, alpha_refine) pair.
  ll1    <- lambda_refine * alpha_refine
  ll2    <- lambda_refine * (1 - alpha_refine)
  B2_act <- matrix(0, n_act, K)
  for (k in seq_len(K))
    B2_act[, k] <- fit_elastic_net_col(R_act, C_act[, k],
                                        lambda_l1 = ll1, lambda_l2 = ll2)
  B2           <- matrix(0, p, K)
  B2[active, ] <- B2_act

  list(B = B2,
       diagnostics = list(
         n_active      = n_act,
         n_stage1_nz   = sum(apply(abs(B1) > 1e-8, 1, any)),
         lambda_g      = lambda_g,      lambda_r      = lambda_r,
         lambda_refine = lambda_refine, alpha_refine  = alpha_refine
       ))
}

# ══════════════════════════════════════════════════════════════════════════════
# 2c. Individual-level multivariate elastic net (mirrors isoTWAS)
# ══════════════════════════════════════════════════════════════════════════════
#
# Requires individual-level X (n×p) and Y (n×K).
# Fits cv.glmnet(mgaussian) at alpha = 0, 0.5, 1; selects per column by
# holdout CV R² (fit.preval), matching multivariate_elasticnet.R exactly.

fit_indiv_glmnet <- function(X, Y, alpha_grid = c(0, 0.5, 1), nfolds = 5L, seed = 1L) {
  if (!requireNamespace("glmnet", quietly = TRUE))
    stop("Package 'glmnet' required for fit_indiv_glmnet")
  p <- ncol(X); K <- ncol(Y)
  B_best  <- matrix(0, p, K)
  r2_best <- rep(-Inf, K)
  set.seed(seed)
  for (alpha in alpha_grid) {
    # keep = TRUE is REQUIRED — without it cv.glmnet returns fit.preval = NULL.
    # In that case pred[,,k] silently evaluates to NULL, Y[,k]-NULL = numeric(0),
    # ss_res = 0, r2k = 1 for every (alpha, column), and alpha=0 (pure ridge)
    # always wins — making IndivEN a dense-ridge estimator instead of isoTWAS EN.
    fit  <- glmnet::cv.glmnet(X, Y, family = "mgaussian", alpha = alpha,
                               nfolds = nfolds, standardize = FALSE,
                               intercept = FALSE, keep = TRUE)
    if (is.null(fit$fit.preval))
      stop("cv.glmnet returned fit.preval = NULL despite keep = TRUE; ",
           "check glmnet version (>= 4.0 required).")
    pred <- fit$fit.preval[, , which.min(fit$cvm)]  # n × K holdout preds
    for (k in seq_len(K)) {
      ss_res <- sum((Y[, k] - pred[, k])^2)
      ss_tot <- sum((Y[, k] - mean(Y[, k]))^2)
      r2k <- max(0, 1 - ss_res / max(ss_tot, 1e-12))
      if (r2k > r2_best[k]) {
        r2_best[k] <- r2k
        cf          <- coef(fit, s = "lambda.min")[[k]]
        B_best[, k] <- cf[-1L]
      }
    }
  }
  list(B = B_best, diagnostics = list(r2_cv_per_col = r2_best))
}

# ══════════════════════════════════════════════════════════════════════════════
# 3. MVEnet  (lambda_s = 0, Omega = I)
# ══════════════════════════════════════════════════════════════════════════════

fit_mvenet <- function(R, C, S = NULL, n = NULL,
                        lambda_g = 0.01, lambda_r = 0.001,
                        max_iter = 5000, tol = 1e-6, ...) {
  K     <- ncol(C)
  Omega <- diag(K)
  res   <- fit_sparse_group_fista(R, C, Omega, lambda_g, 0, lambda_r,
                                   max_iter, tol)
  res$diagnostics$n <- n
  res
}

# ══════════════════════════════════════════════════════════════════════════════
# 4. MRCE — alternating sparse-group FISTA + graphical lasso
# ══════════════════════════════════════════════════════════════════════════════

fit_mrce <- function(R, C, S, n = NULL,
                     lambda_g = 0.01, lambda_s = 0.001, lambda_r = 0.001,
                     lambda_omega = 0.01,
                     max_iter_mrce = 10, tol_mrce = 1e-4,
                     max_iter = 5000, tol = 1e-6, ...) {
  if (!requireNamespace("glasso", quietly = TRUE))
    stop("Package 'glasso' is required for MRCE. Install with: install.packages('glasso')")

  K <- ncol(C)

  # Initialise Omega
  Sigma_init <- shrink_covariance(S, method = if (!is.null(n)) "oas" else "diagonal", n = n)
  Omega <- safe_inverse_psd(Sigma_init)
  B     <- matrix(0, nrow(C), K)

  mrce_iters <- 0L
  for (iter in seq_len(max_iter_mrce)) {
    B_old     <- B
    Omega_old <- Omega

    # Step 1: update B (fixed Omega)
    res <- fit_sparse_group_fista(R, C, Omega, lambda_g, lambda_s, lambda_r,
                                   max_iter, tol, warm_start = B)
    B   <- res$B

    # Step 2: residual covariance
    Sigma_E <- residual_covariance(B, R, C, S)
    Sigma_E <- symmetrise(Sigma_E)

    # Step 3: update Omega (graphical lasso on residual covariance)
    gl_res <- tryCatch(
      glasso::glasso(Sigma_E, rho = lambda_omega, maxit = 100),
      error = function(e) NULL
    )
    if (!is.null(gl_res)) {
      Omega <- gl_res$wi
    } else {
      Sigma_shrink <- shrink_covariance(Sigma_E, method = "diagonal")
      Omega <- safe_inverse_psd(Sigma_shrink)
    }

    mrce_iters <- iter
    b_diff <- max(abs(B - B_old))
    o_diff <- max(abs(Omega - Omega_old))
    if (b_diff < tol_mrce && o_diff < tol_mrce) break
  }

  list(
    B     = B,
    Omega = Omega,
    diagnostics = list(
      mrce_iterations = mrce_iters,
      converged       = mrce_iters < max_iter_mrce,
      n               = n
    )
  )
}

# ══════════════════════════════════════════════════════════════════════════════
# 5. SuSiE-RSS  (native susieR, no rpy2 needed!)
# ══════════════════════════════════════════════════════════════════════════════
#
# C[:,k] ≈ Pearson r.  Convert to z-scores via t-statistic formula:
#   z_k = r * sqrt(n-2) / sqrt(1-r^2)
# susieR::susie_rss internally uses XtX=(n-1)*R, XtY=sqrt(n-1)*z, so
# coef() is on the standardised X,y = C (Pearson r) scale.
# B = coef(fit_k)[-intercept] directly; no back-transform.

fit_susie <- function(R, C, S = NULL, n,
                      L = 10, prior_variance = 0.2,
                      coverage = 0.95, min_abs_corr = 0.5,
                      max_iter = 500, tol = 1e-3,
                      verbose = FALSE, ...) {
  if (!requireNamespace("susieR", quietly = TRUE))
    stop("Package 'susieR' is required. Install: install.packages('susieR')")

  p <- nrow(C); K <- ncol(C)

  # Ensure R is a proper correlation matrix
  R <- symmetrise(R)
  diag(R) <- 1

  # C → z-scores (t-statistic formula)
  r_clip <- pmax(pmin(C, 1 - 1e-6), -1 + 1e-6)
  Z      <- r_clip * sqrt(n - 2) / sqrt(1 - r_clip^2)

  B           <- matrix(0, p, K)
  pip_matrix  <- matrix(0, p, K)
  credible_sets <- vector("list", K)
  n_not_conv  <- 0L

  for (k in seq_len(K)) {
    fit_k <- tryCatch(
      susieR::susie_rss(
        z            = Z[, k],
        R            = R,
        n            = n,
        L            = L,
        prior_variance = prior_variance,
        coverage     = coverage,
        min_abs_corr = min_abs_corr,
        max_iter     = max_iter,
        tol          = tol,
        verbose      = verbose
      ),
      error = function(e) {
        warning(sprintf("susie_rss failed for isoform %d: %s", k, conditionMessage(e)))
        NULL
      }
    )
    if (is.null(fit_k)) next

    # coef() returns (p+1) vector with intercept; strip it
    cf <- coef(fit_k)
    B[, k] <- if (length(cf) == p + 1L) cf[-1L] else cf

    pip_matrix[, k] <- fit_k$pip

    if (!isTRUE(fit_k$converged)) n_not_conv <- n_not_conv + 1L

    # Credible sets
    cs_obj <- fit_k$sets
    cs_list <- list()
    if (!is.null(cs_obj$cs)) {
      for (cs_nm in names(cs_obj$cs)) {
        idx     <- cs_obj$cs[[cs_nm]] - 1L   # 0-indexed to match Python
        pur_row <- tryCatch(as.numeric(cs_obj$purity[cs_nm, ]), error = function(e) NA_real_)
        cs_list <- c(cs_list, list(list(snp_indices = idx, min_abs_corr = pur_row[1])))
      }
    }
    credible_sets[[k]] <- list(cs = cs_list, converged = isTRUE(fit_k$converged), isoform_k = k - 1L)
  }

  if (n_not_conv > 0)
    warning(sprintf("%d/%d isoforms did not converge in susie_rss.", n_not_conv, K))

  pip_combined <- 1 - apply(1 - pip_matrix, 1, prod)

  list(
    B              = B,
    pip_per_isoform = pip_matrix,
    pip_combined    = pip_combined,
    credible_sets   = credible_sets,
    diagnostics     = list(n_not_converged = n_not_conv, n = n, L = L)
  )
}

# ══════════════════════════════════════════════════════════════════════════════
# 6. MVSuSiE-RSS  (native mvsusieR)
# ══════════════════════════════════════════════════════════════════════════════
#
# mvsusie_rss(Z, R, N, prior_variance, ...) — note uppercase N.
# For multivariate Z (p×K), prior_variance must be a K×K matrix (not scalar).
# mvsusie_rss applies PVE adjustment internally when N is provided.
# coef() returns (p+1)×K on the standardised X,y scale = C (Pearson r) scale
# when R is a correlation matrix (diag = 1) — no back-transform needed.
#
# Coefficient scale derivation (R = correlation matrix, so csd=1):
#   XtX = (N-1)*R, XtY = sqrt(N-1)*Z_adj
#   B_posterior ≈ R^{-1} * Z_adj / sqrt(N-1) ≈ C  (large N, Z^2 << N)

fit_mvsusie <- function(R, C, S = NULL, n,
                         L = 10, max_iter = 100, tol = 1e-3,
                         prior_variance = NULL,
                         pip_threshold = 0.1,
                         infinitesimal = FALSE, verbose = FALSE,
                         return_raw = FALSE, ...) {
  if (!requireNamespace("mvsusieR", quietly = TRUE))
    stop("Package 'mvsusieR' required. Install from source: install.packages('/path/to/mvsusieR-master', repos=NULL, type='source')")

  p <- nrow(C); K <- ncol(C)

  # C → z-scores: Z[i,k] = C[i,k] * sqrt(n-1)
  # mvsusie_rss reconstructs XtY = sqrt(N-1)*Z internally; our X'Y = (n-1)*C,
  # so sqrt(n-1)*Z = (n-1)*C → Z = C*sqrt(n-1).  (susie_rss uses a t-statistic
  # convention instead; they differ by ~0.1% at n=500 but are different interfaces.)
  Z <- C * sqrt(n - 1L)

  R <- symmetrise(R); diag(R) <- 1

  # prior_variance MUST be a K×K matrix for multivariate Z.
  # Scalar 0.2 is only valid for univariate (K=1).
  if (is.null(prior_variance)) {
    prior_variance <- if (K == 1L) 0.2 else diag(K) * 0.2
  }

  # N (uppercase) is the mvsusie_rss parameter for sample size.
  # verbosity=0 suppresses per-iteration console output.
  fit_args <- list(Z = Z, R = R, N = n,
                   prior_variance = prior_variance,
                   L = L, max_iter = max_iter, tol = tol,
                   verbosity = 0L)

  res <- tryCatch(
    do.call(mvsusieR::mvsusie_rss, fit_args),
    error = function(e) {
      warning(sprintf("[MVSuSiE] mvsusie_rss() error: %s", conditionMessage(e)))
      NULL
    }
  )

  if (is.null(res)) {
    warning("[MVSuSiE] Falling back to per-isoform susie_rss")
    return(fit_susie(R, C, S, n, L = L, max_iter = max_iter, tol = tol, verbose = verbose))
  }

  # coef() returns (p+1)×K on C scale — strip intercept row, no further scaling.
  B <- .extract_mvsusie_coef(res, p, K)

  if (verbose) {
    message(sprintf("[MVSuSiE] max|B|=%.4f  max|C|=%.4f  ratio=%.3f",
                    max(abs(B)), max(abs(C)),
                    max(abs(B)) / max(max(abs(C)), 1e-10)))
  }

  pip <- if (!is.null(res$pip)) as.numeric(res$pip) else rep(NA_real_, p)

  # Zero out rows whose combined PIP is below pip_threshold.
  # MVSuSiE posterior means for non-selected SNPs are O(1e-6) floating-point
  # residuals, not true effects. PIP thresholding gives the same sparsity
  # semantics as LASSO's exact zeros.
  if (!anyNA(pip) && pip_threshold > 0)
    B[pip < pip_threshold, ] <- 0

  nz <- sum(apply(abs(B) > 1e-8, 1, any))
  out <- list(
    B           = B,
    pip         = pip,
    diagnostics = list(n_nonzero_rows = nz, n = n, L = L,
                       pip_threshold  = pip_threshold,
                       converged = !is.null(res$converged) && isTRUE(res$converged))
  )
  if (isTRUE(return_raw)) out$raw <- res
  out
}

.extract_mvsusie_coef <- function(res, p, K) {
  # Path 1: coef() S3 method → (p+1)×K matrix
  cf <- tryCatch(coef(res), error = function(e) NULL)
  if (!is.null(cf)) {
    cf <- as.matrix(cf)
    if (nrow(cf) == p + 1L) cf <- cf[-1L, , drop = FALSE]
    if (nrow(cf) == p && ncol(cf) == K) return(cf)
  }
  # Path 2: b1 slot — L×p×K array; sum over L dimension
  b1 <- res[["b1"]]
  if (!is.null(b1) && length(dim(b1)) == 3L) {
    out <- apply(b1, c(2L, 3L), sum)   # p×K
    if (nrow(out) == p && ncol(out) == K) return(out)
  }
  # Path 3: alpha (L×p) × b1 fallback — only valid for K=1 (univariate path).
  # When b1 is 2D and K>1, the multivariate structure is missing; return zeros.
  alpha <- res[["alpha"]]; mu1 <- res[["b1"]]
  if (!is.null(alpha) && !is.null(mu1) && is.matrix(mu1)) {
    if (K > 1L) {
      warning("[MVSuSiE] b1 is 2D but K>1 — multivariate extraction failed; returning zeros.")
      return(matrix(0, p, K))
    }
    out <- matrix(0, p, 1L)
    out[, 1L] <- colSums(alpha * mu1)
    return(out)
  }
  warning("[MVSuSiE] Could not extract posterior mean; returning zeros.")
  matrix(0, p, K)
}

# ══════════════════════════════════════════════════════════════════════════════
# 6b. MVSuSiE-Select → Ridge-Refit  (ported from smip_codex, 2026-05-18 spec)
# ══════════════════════════════════════════════════════════════════════════════
#
# Stage 1: mvsusie_rss credible sets (h²-free) → shared SNP support A.
# Stage 2: for each isoform k, ridge on (R[A,A], C[A,k]) only.
# Supersedes the dense MVSuSiE_RR ridge (relative-evidence) approach: by
# hard-selecting MVSuSiE's CS support before ridging, B stays row-sparse
# (|A| ≪ p) so noise SNPs cannot re-enter through small weights.
#
# `coverage` is recorded but currently uses mvsusie_rss's default
# (fit_mvsusie does not forward it); selection stays h²-free regardless.

# Extract a SHARED SNP support from an mvsusie_rss object.
#   1. union of credible sets (raw$sets$cs or raw$cs) that pass purity
#      (min pairwise |R| >= min_abs_corr; single-SNP CS auto-pass)
#   2. else top-L pip rows
#   3. else empty
.extract_mvsusie_cs <- function(raw, p, L, pip, R, min_abs_corr = 0.5) {
  cs <- NULL
  if (!is.null(raw)) {
    if (!is.null(raw$sets) && !is.null(raw$sets$cs)) cs <- raw$sets$cs
    else if (!is.null(raw$cs))                       cs <- raw$cs
  }
  keep <- integer(0)
  if (!is.null(cs) && length(cs)) {
    for (s in cs) {
      idx <- as.integer(s); idx <- idx[idx >= 1L & idx <= p]
      if (length(idx) < 1L) next
      if (length(idx) > 1L) {
        sub <- abs(R[idx, idx, drop = FALSE])
        if (min(sub[lower.tri(sub)]) < min_abs_corr) next
      }
      keep <- union(keep, idx)
    }
  }
  if (length(keep) > 0L)
    return(list(selected = sort(keep), source = "cs"))
  if (!is.null(pip) && any(is.finite(pip))) {
    pv <- pip; pv[!is.finite(pv)] <- -Inf
    sel <- sort(order(pv, decreasing = TRUE)[seq_len(min(L, p))])
    return(list(selected = sel, source = "pip_topL"))
  }
  list(selected = integer(0), source = "empty")
}

# Summary-only GCV for ridge λ on the selected subset.
# RSS_summary(λ) = s_kk - 2 b'c + b'R_A b ;  tr H(λ) = Σ d_i/(d_i+λ)
# GCV(λ) = n · RSS / (n - trH)^2 ; choose minimiser on `grid`.
.ridge_gcv_lambda <- function(R_A, c_col, s_kk, n, grid) {
  eg <- eigen(R_A, symmetric = TRUE)
  d  <- pmax(eg$values, 0)
  z  <- as.numeric(crossprod(eg$vectors, c_col))   # V' c
  best_l <- grid[1L]; best_g <- Inf
  for (lam in grid) {
    bc  <- sum(z^2 / (d + lam))
    bRb <- sum(z^2 * d / (d + lam)^2)
    rss <- s_kk - 2 * bc + bRb
    trH <- sum(d / (d + lam))
    den <- n - trH
    if (den <= 0) next
    g <- n * rss / den^2
    if (is.finite(g) && g < best_g) { best_g <- g; best_l <- lam }
  }
  best_l
}

fit_mvsusie_select_ridge <- function(R, C, S = NULL, n,
                                      L = 20L, coverage = 0.95,
                                      min_abs_corr = 0.5,
                                      lambda_c = 1e-2,
                                      lambda_method = c("fixed", "gcv"),
                                      gcv_grid = 10^seq(-4, -1, length.out = 8),
                                      ...) {
  lambda_method <- match.arg(lambda_method)
  p <- nrow(C); K <- ncol(C)
  mv  <- tryCatch(
    fit_mvsusie(R, C, S, n, L = L, pip_threshold = 0, return_raw = TRUE),
    error = function(e) NULL)
  pip <- if (!is.null(mv)) mv$pip else NULL
  raw <- if (!is.null(mv)) mv$raw else NULL
  sel <- .extract_mvsusie_cs(raw, p, L, pip, R, min_abs_corr)
  A   <- sel$selected
  B   <- matrix(0, p, K)
  lam_per <- rep(NA_real_, K)
  if (length(A) >= 1L) {
    R_A <- R[A, A, drop = FALSE]
    C_A <- C[A, ,  drop = FALSE]
    s_d <- mean(diag(R_A))
    IA  <- diag(length(A))
    for (k in seq_len(K)) {
      lam <- if (lambda_method == "gcv") {
        s_kk <- if (!is.null(S)) S[k, k] else 1
        tryCatch(.ridge_gcv_lambda(R_A, C_A[, k], s_kk, n, gcv_grid),
                 error = function(e) lambda_c * s_d)
      } else lambda_c * s_d
      lam_per[k] <- lam
      B[A, k] <- solve(R_A + lam * IA, C_A[, k])
    }
  }
  list(B = B, selected = A, n_selected = length(A), source = sel$source,
       lambda_per_iso = lam_per,
       diagnostics = list(L = L, coverage = coverage,
                          min_abs_corr = min_abs_corr,
                          lambda_method = lambda_method,
                          source = sel$source,
                          mvsusie = if (!is.null(mv)) mv$diagnostics else NULL))
}

# ══════════════════════════════════════════════════════════════════════════════
# 7. MVSuSiE → UniEN two-stage model
# ══════════════════════════════════════════════════════════════════════════════
#
# Stage 1: MVSuSiE selects causal SNPs via PIP threshold (Bayesian, no EBIC).
# Stage 2: Per-isoform univariate elastic net on the active set only.
#           lambda_l1=0 (no extra sparsification; MVSuSiE already pruned the set)
#           lambda_l2=0.001 (small ridge for numerical stability)
# No EBIC used — MVSuSiE handles selection; elastic net recovers predictive weights.

fit_mvsusie_en <- function(R, C, S = NULL, n,
                            pip_threshold = 0.1,
                            lambda_l1     = 0.0,
                            lambda_l2     = 1e-3,
                            ...) {
  p <- nrow(C); K <- ncol(C)

  # Stage 1: run MVSuSiE, get PIPs; B from MVSuSiE is discarded.
  mv_res <- fit_mvsusie(R, C, S, n, pip_threshold = pip_threshold, ...)
  pip    <- mv_res$pip

  if (is.null(pip) || anyNA(pip)) {
    warning("[MVSuSiE_EN] PIP unavailable; returning MVSuSiE B.")
    return(mv_res)
  }

  active <- which(pip >= pip_threshold)

  if (length(active) == 0L)
    return(list(B = matrix(0, p, K),
                pip = pip,
                diagnostics = list(n_active = 0L, stage = "MVSuSiE_EN")))

  R_act <- R[active, active, drop = FALSE]
  C_act <- C[active,       , drop = FALSE]
  n_act <- length(active)

  # Stage 2: fit elastic net per isoform on active set.
  B2_act <- matrix(0, n_act, K)
  for (k in seq_len(K))
    B2_act[, k] <- fit_elastic_net_col(R_act, C_act[, k],
                                        lambda_l1 = lambda_l1,
                                        lambda_l2 = lambda_l2)

  B2           <- matrix(0, p, K)
  B2[active, ] <- B2_act

  list(B = B2,
       pip = pip,
       diagnostics = list(
         n_active      = n_act,
         active_snps   = active,
         lambda_l1     = lambda_l1,
         lambda_l2     = lambda_l2,
         pip_threshold = pip_threshold,
         stage         = "MVSuSiE_EN"
       ))
}

# ══════════════════════════════════════════════════════════════════════════════
# 8. SuSiE-Inf  (via reticulate → Python susieinf)
# ══════════════════════════════════════════════════════════════════════════════
#
# susieinf is a Python package (FinucaneLab/fine-mapping-inf). This wrapper
# calls it via reticulate. Each isoform is fit independently (univariate method).
# Returns: sparse effects + infinitesimal background per isoform.

fit_susie_inf <- function(R, C, S = NULL, n,
                           L = 10, maxiter = 100,
                           verbose = FALSE, ...) {
  if (!requireNamespace("reticulate", quietly = TRUE))
    stop("Package 'reticulate' required for SuSiE-Inf: install.packages('reticulate')")

  susinf <- tryCatch(reticulate::import("susieinf"), error = function(e) {
    stop("Python package 'susieinf' not found. Install: pip install susieinf")
  })

  p <- nrow(C); K <- ncol(C)
  B <- matrix(0, p, K)

  for (k in seq_len(K)) {
    # z_k = C[,k] * (n-1)/sqrt(n)  (susieinf convention)
    z_k      <- C[, k] * ((n - 1) / sqrt(n))
    meansq_k <- (n - 1) / n   # sum(y^2)/n for standardised y

    res_k <- tryCatch(
      susinf$susie(
        z       = z_k,
        meansq  = meansq_k,
        n       = as.integer(n),
        L       = as.integer(L),
        LD      = R,
        maxiter = as.integer(maxiter),
        verbose = verbose
      ),
      error = function(e) {
        warning(sprintf("susieinf failed for isoform %d: %s", k, conditionMessage(e)))
        NULL
      }
    )
    if (is.null(res_k)) next

    pip_mat       <- as.matrix(res_k[["PIP"]])       # p × L
    mu_mat        <- as.matrix(res_k[["mu"]])        # p × L
    alpha_vec     <- as.numeric(res_k[["alpha"]])    # p  (infinitesimal)
    expected_sparse <- rowSums(pip_mat * mu_mat)
    B[, k]        <- expected_sparse + alpha_vec
  }

  list(B = B, diagnostics = list(L = L, n = n, method = "susieinf"))
}

# ══════════════════════════════════════════════════════════════════════════════
# 9. MR-MASH-RSS  (Morgante et al. 2023, PLoS Genetics)
# ══════════════════════════════════════════════════════════════════════════════
#
# Multivariate Bayesian regression with mixture-of-normals prior, fitted from
# summary statistics via mr.mash.rss().
#
# Model:  B ~ Σ_k w0_k * N(0, S0_k)   (K×K prior covariance per SNP row)
#         Y ≈ X B + E,  E ~ N(0, V⊗I)
#
# Input convention (matching SMIP):
#   Z[i,k] = C[i,k] * sqrt(n-1)     →  XtY = Z * sqrt(n-1) = X'Y  ✓
#   covY    = S  (isoform covariance, or I when use_S=FALSE)
#   V       = shrunk(S)  (residual covariance initial value)
#
# use_S controls whether isoform covariance S enters the model:
#   TRUE  → covY = S, V init from S, prior hetgrid uses full off-diagonal range
#   FALSE → covY = I, V = I (treats isoforms as independent — same as running
#           K separate univariate mr.mash models)
#
# SMIP source path (used when mr.mashr is not installed as a package):
.MRMASHR_SRC <- "/Users/wangshixian/Documents/project/mr.mashr-master/R"

.load_mrmashr <- local({
  env <- NULL
  function() {
    if (!is.null(env)) return(env)
    if (requireNamespace("mr.mashr", quietly = TRUE)) {
      env <<- asNamespace("mr.mashr")
      return(env)
    }
    if (!dir.exists(.MRMASHR_SRC))
      stop("mr.mashr not installed and source not found at: ", .MRMASHR_SRC)
    e <- new.env(parent = globalenv())
    for (f in list.files(.MRMASHR_SRC, pattern = "[.]R$", full.names = TRUE)) {
      if (!grepl("RcppExports", f)) source(f, local = e)
    }
    env <<- e
    e
  }
})

fit_mrmashr <- function(R, C, S = NULL, n,
                        use_S         = TRUE,
                        hetgrid       = c(0, 0.25, 0.5, 0.75, 1),
                        grid_mult     = sqrt(2),
                        update_V      = FALSE,
                        pip_threshold = 0.5,
                        max_iter      = 2000,
                        tol           = 1e-4,
                        verbose       = FALSE, ...) {
  mr <- .load_mrmashr()

  p <- nrow(C); K <- ncol(C)
  R_fit <- symmetrise(R); diag(R_fit) <- 1

  # ── Z-scores: Z = C * sqrt(n-1) matches mr.mash.rss internal XtY = Z*sqrt(n-1) = X'Y
  Z <- C * sqrt(n - 1L)

  # ── Response covariance and initial residual covariance
  if (!is.null(S) && use_S) {
    covY <- symmetrise(S)
    V    <- shrink_covariance(S, method = if (!is.null(n)) "oas" else "diagonal", n = n)
  } else {
    covY <- diag(K)
    V    <- diag(K)
  }

  # ── Effect-size grid from marginal Pearson-r estimates
  C_clip <- pmax(pmin(C, 1 - 1e-6), -1 + 1e-6)
  Shat   <- sqrt(pmax((1 - C_clip^2) / max(n - 2L, 1L), 1e-12))
  grid   <- tryCatch(
    mr$autoselect.mixsd(list(Bhat = C, Shat = Shat), mult = grid_mult)^2,
    error = function(e) c(0.001, 0.01, 0.1, 1)
  )
  grid <- unique(c(grid, 0.001, 0.01, 0.1))   # ensure reasonable coverage

  # ── Canonical prior: singletons (isoform-specific) + shared (hetgrid)
  S0_base <- mr$compute_canonical_covs(K, singletons = TRUE, hetgrid = hetgrid)
  S0      <- mr$expand_covs(S0_base, grid, zeromat = TRUE)

  # Initialise: 99% mass on null component, rest spread uniformly
  w0 <- c(0.99, rep(0.01 / (length(S0) - 1L), length(S0) - 1L))

  # ── Fit
  fit <- tryCatch(
    mr$mr.mash.rss(
      Z            = Z,
      R            = R_fit,
      covY         = covY,
      n            = n,
      S0           = S0,
      w0           = w0,
      V            = V,
      tol          = tol,
      max_iter     = max_iter,
      update_V     = update_V,
      update_w0    = TRUE,
      w0_threshold = 1e-8,
      compute_ELBO = TRUE,
      verbose      = verbose,
      version      = "R",     # pure-R: no compiled Rcpp needed
      check_R      = FALSE
    ),
    error = function(e) {
      warning(sprintf("[MRMashr] mr.mash.rss() failed: %s", conditionMessage(e)))
      NULL
    }
  )

  if (is.null(fit)) {
    warning("[MRMashr] returning zero matrix")
    return(list(B = matrix(0, p, K),
                diagnostics = list(converged = FALSE, n = n, use_S = use_S)))
  }

  # ── Extract B (posterior means): mu1 is already p×K
  B <- as.matrix(fit$mu1)
  if (!is.matrix(B) || nrow(B) != p || ncol(B) != K)
    B <- matrix(0, p, K)

  # ── Inclusion probability: P(active) = 1 - w1[i, null_component]
  # zeromat=TRUE puts the null (zero) matrix as the LAST component in expand_covs
  # but the first w0 slot is the null weight we set as 0.99.
  # In mr.mash the null component position is the one with w0[1]=0.99 → index 1.
  pip <- if (!is.null(fit$w1) && ncol(fit$w1) >= 1L)
    as.numeric(1 - fit$w1[, 1L])
  else
    rep(NA_real_, p)

  # Zero out rows whose inclusion probability is below pip_threshold.
  # mr.mash posterior means are continuous-shrinkage (never exactly zero);
  # PIP thresholding gives the same sparsity semantics as LASSO's exact zeros.
  if (!anyNA(pip) && pip_threshold > 0)
    B[pip < pip_threshold, ] <- 0

  nz <- sum(apply(abs(B) > 1e-8, 1, any))
  list(
    B    = B,
    pip  = pip,
    diagnostics = list(
      converged      = isTRUE(fit$converged),
      n_nonzero_rows = nz,
      ELBO           = fit$ELBO,
      n_iter         = nrow(fit$progress),
      n              = n,
      use_S          = use_S,
      pip_threshold  = pip_threshold,
      n_components   = length(S0)
    )
  )
}
