# pseudo_validation.R — summary-statistics predictive-quality criteria
#
# Authoritative design:
#   docs/superpowers/specs/2026-05-16-summary-stat-selection-design.md  (§4)
#
# M2: lassosum_score()     — fdrtool-shrunk cosine, zero MC
# M3: pseudo_r2_hybrid()   — closed-form PUMAS expectation, zero MC, no refit
# M4: ld_blocks(), sample_C_test_block(), pumas_refit()  — PUMAS MC + refit
#
# All scores follow "larger = better". Aggregations returned per spec §2.5:
#   per_col       — K-vector
#   per_col_mean  — scalar, primary selection signal
#   joint         — scalar, multivariate form for benchmark comparison

if (!exists("%||%")) {
  `%||%` <- function(a, b) if (is.null(a)) b else a
}

.PV_EPS <- 1e-12

# ── M2: lassosum_score ────────────────────────────────────────────────────────
#
# Per column k (spec §4.1):
#   lfdr_k       = fdrtool(C[,k]/sqrt(S_kk), statistic="correlation")$lfdr
#   C_shrunk[,k] = C[,k] * (1 - lfdr_k)
#   f_k          = (B_k' C_shrunk[,k]) / sqrt(max(B_k' R B_k, eps))
#
# `shrink = FALSE` bypasses fdrtool entirely (raw cosine f_k = B_k'C_k /
# sqrt(B_k'R B_k)) — this is the form the M2 equivalence gate checks against
# lassosum's pseudovalidationR(), and the only path usable without fdrtool.

lassosum_score <- function(B, R, C, S, n, shrink = TRUE) {
  p <- nrow(B); K <- ncol(B)
  s_diag <- diag(S)

  if (shrink) {
    if (!requireNamespace("fdrtool", quietly = TRUE))
      stop("lassosum_score(shrink=TRUE) requires the 'fdrtool' package ",
           "(install.packages('fdrtool')). Use shrink=FALSE for the raw ",
           "cosine score, which needs no extra dependency.")
    C_use <- C
    for (k in seq_len(K)) {
      sk <- sqrt(max(s_diag[k], .PV_EPS))
      ft <- tryCatch(
        fdrtool::fdrtool(as.numeric(C[, k]) / sk,
                         statistic = "correlation", plot = FALSE,
                         verbose = FALSE),
        error = function(e) NULL)
      if (is.null(ft)) {                       # degenerate column → no signal
        C_use[, k] <- 0
      } else {
        C_use[, k] <- C[, k] * (1 - ft$lfdr)
      }
    }
  } else {
    C_use <- C
  }

  RB   <- R %*% B
  B_RB <- colSums(B * RB)                       # K-vec: B_k' R B_k
  B_C  <- colSums(B * C_use)                    # K-vec: B_k' C_shrunk_k
  f_k  <- B_C / sqrt(pmax(B_RB, .PV_EPS))
  f_k[!is.finite(f_k)] <- 0

  list(per_col      = f_k,
       per_col_mean = mean(f_k),
       joint        = sum(f_k))
}

# ── M3: pseudo_r2_hybrid ──────────────────────────────────────────────────────
#
# Closed-form ranking-equivalent reduction of the PUMAS expected pseudo-R²
# (spec §4.2). No MC, no refit — fits and evaluates on the same C, so it is
# in-sample-biased; kept as a fast baseline for the calibration study.
#
#   R2_k = (B_k' C_k)^2 / max(S_kk * B_k' R B_k, eps)         clamped to [0,1]
#   joint = tr((B'C)(B'C)' S^{-1}) / tr((B'R B) S^{-1})

pseudo_r2_hybrid <- function(B, R, C, S, n = NULL) {
  K <- ncol(B)
  s_diag <- diag(S)

  RB   <- R %*% B
  B_RB <- colSums(B * RB)                       # K-vec
  B_C  <- colSums(B * C)                        # K-vec
  den  <- pmax(s_diag * B_RB, .PV_EPS)
  r2_k <- pmax(0, pmin(1, (B_C^2) / den))
  r2_k[!is.finite(r2_k)] <- 0

  # Multivariate joint form
  BtC  <- crossprod(B, C)                       # K×K
  BtRB <- crossprod(B, RB)                      # K×K
  Sinv <- tryCatch(safe_inverse_psd(S),
                    error = function(e) diag(1 / pmax(s_diag, .PV_EPS)))
  num_j <- sum(diag(BtC %*% t(BtC) %*% Sinv))
  den_j <- sum(diag(BtRB %*% Sinv))
  joint <- if (den_j > .PV_EPS) num_j / den_j else 0

  list(per_col      = r2_k,
       per_col_mean = mean(r2_k),
       joint        = joint)
}

# ── M4: PUMAS strict — block-LD C_test sampling + subtraction split + refit ────
#
# Spec §4.3/§4.4. Convention: alpha = TRAIN fraction.
#   N_tr = round(alpha*n), N_te = n - N_tr
#   E[C_test] = (1-alpha)*C
#   Sigma_test^(k) = (N_te*N_tr/n) * S_kk * R / (n-1)^2   (per col)
#     The /(n-1)^2 converts PUMAS's XtY-space sampling covariance into our
#     normalized C = X'Y/(n-1) space. Omitting it (the original bug) inflated
#     the injected C_test noise by ~(n-1)^2, swamping the signal and making
#     pumas-strict ~uninformative at all h2. See docs/pumas_pseudocv_analysis.html.
#   C_train   = C - C_test ;  refit B^(r) = fit_fn(R, C_train, S, N_tr, params)
#   R2_k^(r)  = (B_k' C_test_k)^2 / max(S_kk * B_k' R B_k, eps)
# Final returned B is refit ONCE on the full C with the full n.

# Data-driven contiguous LD blocks; single-block fallback per spec §6.
ld_blocks <- function(R, ld_split_args = list()) {
  p <- nrow(R)
  single <- list(seq_len(p))
  if (is.null(ld_split_args) || isFALSE(ld_split_args$enabled %||% TRUE))
    return(single)
  if (!requireNamespace("bigsnpr", quietly = TRUE) ||
      !requireNamespace("Matrix",  quietly = TRUE))
    return(single)

  thr_r2 <- ld_split_args$thr_r2   %||% 0.1
  min_sz <- ld_split_args$min_size %||% 20L
  max_sz <- ld_split_args$max_size %||% min(500L, p)

  tryCatch({
    corr <- methods::as(Matrix::Matrix(R, sparse = TRUE), "symmetricMatrix")
    sp <- bigsnpr::snp_ldsplit(corr, thr_r2 = thr_r2,
                               min_size = min_sz, max_size = max_sz)
    if (is.null(sp) || nrow(sp) == 0L) return(single)
    sizes <- sp$all_size[[ which.max(sp$n_block) ]]
    if (length(sizes) < 2L || sum(sizes) != p) return(single)
    ends   <- cumsum(sizes)
    starts <- c(1L, utils::head(ends, -1L) + 1L)
    Map(function(s, e) s:e, starts, ends)
  }, error = function(e) single)
}

# Per-block projection matrices P^(b) for
#   Sigma^(b) = (N_te*N_tr/n) / (n-1)^2 * R^(b).
# The /(n-1)^2 maps PUMAS's XtY-space sampling covariance into our normalized
# C = X'Y/(n-1) space (C_test = XtY_test/(n-1) => Var divided by (n-1)^2).
# S_kk scaling is applied per column at sample time (sample_C_test_block).
.pumas_setup <- function(R, blocks, n_te, n_tr, n) {
  scal <- (n_te * n_tr) / n / (n - 1)^2
  lapply(blocks, function(idx) {
    Rb <- R[idx, idx, drop = FALSE]
    Sb <- scal * Rb + 1e-8 * diag(length(idx))
    eg <- eigen(symmetrise(Sb), symmetric = TRUE)
    eg$vectors %*% diag(sqrt(pmax(eg$values, 0)), length(idx))
  })
}

# One C_test draw: C_test[,k] = (1-alpha)*C[,k] + sqrt(S_kk) * blockwise(P %*% z)
# Per spec §4.3 the same standardized draw is shared across columns, scaled by
# sqrt(S_kk). (Cross-isoform noise independence is an open question, §11.)
sample_C_test_block <- function(C, S, blocks, P_list, alpha) {
  p <- nrow(C); K <- ncol(C)
  vp <- numeric(p)
  for (b in seq_along(blocks)) {
    idx <- blocks[[b]]
    vp[idx] <- as.numeric(P_list[[b]] %*% rnorm(length(idx)))
  }
  s_sd <- sqrt(pmax(diag(S), .PV_EPS))
  (1 - alpha) * C + outer(vp, s_sd)            # p×K
}

# Run expr with a deterministic local RNG state; restore the caller's global
# stream on exit so pumas_refit never perturbs it (spec §6).
.with_local_seed <- function(seed, expr) {
  has_old <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (has_old) {
    old <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    on.exit(assign(".Random.seed", old, envir = .GlobalEnv), add = TRUE)
  } else {
    on.exit(if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
              rm(".Random.seed", envir = .GlobalEnv), add = TRUE)
  }
  set.seed(seed)
  force(expr)
}

pumas_refit <- function(fit_fn, R, C, S, n,
                        alpha         = 0.7,
                        n_rep         = 30L,
                        seed          = 0L,
                        ld_split_args = list(thr_r2 = 0.1),
                        params        = list()) {
  stopifnot(alpha > 0, alpha < 1, n_rep >= 1)
  p <- nrow(C); K <- ncol(C)
  n_tr <- max(1L, round(alpha * n))
  n_te <- max(1L, n - n_tr)
  s_diag <- diag(S)

  blocks <- ld_blocks(R, ld_split_args)
  P_list <- .pumas_setup(R, blocks, n_te, n_tr, n)

  Sinv <- tryCatch(safe_inverse_psd(S),
                   error = function(e) diag(1 / pmax(s_diag, .PV_EPS)))

  r2_mat     <- matrix(NA_real_, n_rep, K)
  r2_mat_std <- matrix(NA_real_, n_rep, K)   # §5a: PUMAS get_sumR2 weight-std
  joint_vec  <- rep(NA_real_, n_rep)

  # Faithful to PUMAS get_sumR2: center + scale each weight column before
  # scoring. Scaling alone leaves R²=cov²/(varY·varŶ) invariant; the *centering*
  # is what changes the ranking, so this is a genuine A/B variant.
  .std_cols <- function(M) {
    apply(M, 2, function(w) {
      sw <- stats::sd(w)
      if (!is.finite(sw) || sw < .PV_EPS) return(rep(0, length(w)))
      (w - mean(w)) / sw
    })
  }

  .with_local_seed(seed, {
    for (r in seq_len(n_rep)) {
      C_te <- sample_C_test_block(C, S, blocks, P_list, alpha)
      C_tr <- C - C_te
      Br <- tryCatch(
        do.call(fit_fn, c(list(R = R, C = C_tr, S = S, n = n_tr), params))$B,
        error = function(e) NULL)
      if (is.null(Br) || any(!is.finite(Br))) next

      RB   <- R %*% Br
      B_C  <- colSums(Br * C_te)
      B_RB <- colSums(Br * RB)
      # Spec §4.3 / PUMAS get_sumR2: NO upper clamp (capping at 1 saturates the
      # score in the n>>p / weak-penalty regime and destroys discrimination).
      # Only floor at 0 (a negative pseudo-R² means worse-than-mean).
      r2_mat[r, ] <- pmax(0, (B_C^2) / pmax(s_diag * B_RB, .PV_EPS))

      # §5a standardized-weight score (PUMAS get_sumR2 convention)
      Bs    <- .std_cols(matrix(Br, p, K))
      RBs   <- R %*% Bs
      Bs_C  <- colSums(Bs * C_te)
      Bs_RB <- colSums(Bs * RBs)
      r2_mat_std[r, ] <- pmax(0, (Bs_C^2) / pmax(s_diag * Bs_RB, .PV_EPS))

      BtC  <- crossprod(Br, C_te)
      BtRB <- crossprod(Br, RB)
      dj   <- sum(diag(BtRB %*% Sinv))
      joint_vec[r] <- if (dj > .PV_EPS)
        sum(diag(BtC %*% t(BtC) %*% Sinv)) / dj else 0
    }
  })

  ok_draws  <- which(is.finite(joint_vec))
  n_failed  <- n_rep - length(ok_draws)

  if (length(ok_draws) < n_rep / 2) {
    return(list(score = -Inf, score_std = -Inf, score_joint = -Inf,
                score_per_col = rep(-Inf, K),
                score_k_draw_mat = r2_mat,
                B_final = NULL, n_failed_draws = n_failed))
  }

  score_per_col <- colMeans(r2_mat[ok_draws, , drop = FALSE])
  score         <- mean(score_per_col)
  score_std     <- mean(colMeans(r2_mat_std[ok_draws, , drop = FALSE]))
  score_joint   <- mean(joint_vec[ok_draws])

  B_final <- tryCatch(
    do.call(fit_fn, c(list(R = R, C = C, S = S, n = n), params))$B,
    error = function(e) NULL)

  list(score            = score,
       score_std        = score_std,
       score_joint      = score_joint,
       score_per_col    = score_per_col,
       score_k_draw_mat = r2_mat,
       B_final          = B_final,
       n_failed_draws   = n_failed)
}
