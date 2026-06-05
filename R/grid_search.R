# grid_search.R — EBIC-based lambda grid search with per-isoform alpha selection
#
# Mirrors the per-column alpha selection in isoTWAS multivariate_elasticnet.R:145-150.
# For each alpha in alpha_grid, runs the full lambda optimisation and keeps the
# per-column best-EBIC candidate in the final assembled B.
#
# Provides:
#   lambda_max_group(C)            — KKT upper bound for lambda_g
#   lambda_max_sparse(C)           — KKT upper bound for lambda_s
#   lambda_max_omega(S)            — upper bound for glasso lambda_omega
#   build_lambda_grid(...)
#   .per_col_assembly(...)         — private: per-column EBIC alpha selection
#   ebic_grid_search_mvenet(...)   — alpha_grid, 1-D lambda_total sweep
#   ebic_grid_search_sg(...)       — alpha_grid + inner group/element mix sweep
#   ebic_grid_search_mrce(...)     — alpha_grid + inner mix + fixed Omega sweep
#   ebic_grid_search_univariate(...)

# ── KKT upper bounds ──────────────────────────────────────────────────────────

lambda_max_group <- function(C) {
  # max_j ||C[j,:]||_2  — KKT bound for the group lasso term
  max(sqrt(rowSums(C^2)))
}

lambda_max_sparse <- function(C) {
  # max_{j,k} |C[j,k]|  — KKT bound for element-wise L1
  max(abs(C))
}

lambda_max_omega <- function(S) {
  # max off-diagonal |S[j,k]|  — upper bound for graphical lasso
  diag(S) <- 0
  max(abs(S))
}

# ── Log-spaced lambda grid ────────────────────────────────────────────────────

build_lambda_grid <- function(lmax, nlambda = 50, lmin_ratio = 0.01) {
  lmin <- lmax * lmin_ratio
  exp(seq(log(lmax), log(lmin), length.out = nlambda))
}

# ── Single-fit EBIC wrapper ───────────────────────────────────────────────────

.ebic_fit <- function(fit_fn, R, C, S, n, params, gamma,
                       criterion = "ebic", criterion_args = list(),
                       df_method = "element") {

  if (criterion == "pseudo_r2_strict") {
    out <- pumas_refit(fit_fn, R, C, S, n,
                       alpha         = criterion_args$alpha   %||% 0.7,
                       n_rep         = criterion_args$n_rep    %||% 30L,
                       seed          = criterion_args$seed     %||% 0L,
                       ld_split_args = criterion_args$ld_split %||% list(),
                       params        = params)
    df <- if (is.null(out$B_final)) 0L else sum(abs(out$B_final) > 1e-8)
    return(list(B = out$B_final, ebic = -out$score, score_raw = out$score,
                direction = "max", df = df, mean_r2 = NA_real_,
                params = params))
  }

  tryCatch({
    res <- do.call(fit_fn, c(list(R = R, C = C, S = S, n = n), params))
    sc  <- eval_criterion(criterion, res$B, R, C, S, n,
                          c(criterion_args,
                            list(gamma = gamma, df_method = df_method)))
    dir       <- CRITERION_TABLE[[criterion]]$direction
    score_min <- if (dir == "max") -sc$score else sc$score
    list(B = res$B, ebic = score_min, score_raw = sc$score, direction = dir,
         mean_r2 = sc$aux$mean_r2 %||% NA_real_, df = sc$df, params = params)
  }, error = function(e) {
    list(B = NULL, ebic = Inf, score_raw = NA_real_, mean_r2 = 0,
         df = 0, params = params)
  })
}

# ── Per-column EBIC assembly ──────────────────────────────────────────────────
#
# Mirrors isoTWAS multivariate_elasticnet.R lines 145-150, but using a
# complexity-penalised criterion instead of in-sample R²_app.
#
# WHY NOT R²_app: isoTWAS uses holdout CV-R² (fit.preval from cv.glmnet).
# R²_app is in-sample and always favours the least-sparse model (ridge/alpha=0),
# regardless of true signal. The summary-level analog of holdout CV is per-column
# EBIC, which penalises the number of nonzero coefficients in column k:
#
#   EBIC_k = n * log(Sigma_E[k,k]) + (log(n) + 2*gamma*log(p)) * df_k
#
# where df_k = #{j : |B[j,k]| > 0}. This selects the alpha that best trades
# fit vs complexity for each isoform independently.
#
# Arguments
#   B_list     list of p×K matrices, one per alpha (NULL = failed fit, skipped)
#   alpha_grid numeric vector parallel to B_list
#   R, C, S    summary statistics
#   n          sample size (for EBIC penalty)
#   gamma      EBIC hyperparameter (default 1.0; higher = more conservative)
# Returns
#   list(B, r2_mat [n_alpha × K], ebic_col_mat [n_alpha × K],
#        best_alpha_per_col [K-vector])

.per_col_assembly <- function(B_list, alpha_grid, R, C, S, n, gamma = 1.0,
                               criterion = c("ebic", "bic", "aic",
                                             "lassosum_score",
                                             "pseudo_r2_hybrid"),
                               criterion_args = list()) {
  criterion <- match.arg(criterion)
  if (criterion == "pseudo_r2_strict")
    stop("pseudo_r2_strict is not supported in per-column assembly (spec §5.3)")
  n_alpha <- length(B_list)
  p <- nrow(C); K <- ncol(C)

  # ebic_col_mat holds each criterion's NATURAL score (ic: lower better;
  # ss: higher better). For ic this is byte-identical to the previous inline
  # formula via eval_criterion()'s per_col path (M1 equivalence gate).
  dir <- CRITERION_TABLE[[criterion]]$direction
  fill <- if (dir == "min") Inf else -Inf
  ebic_col_mat <- matrix(fill, n_alpha, K,
                         dimnames = list(paste0("alpha=", alpha_grid), NULL))
  r2_mat       <- matrix(0,    n_alpha, K,
                         dimnames = list(paste0("alpha=", alpha_grid), NULL))
  args <- c(criterion_args, list(gamma = gamma))

  for (ai in seq_len(n_alpha)) {
    B <- B_list[[ai]]
    if (is.null(B)) next
    ev <- eval_criterion(criterion, B, R, C, S, n, args, mode = "per_col")
    ebic_col_mat[ai, ] <- ev$score
    r2_mat[ai, ]       <- ev$aux$r2_per_col %||% rep(0, K)
  }

  # Direction-normalized selection: minimize for ic, maximize for ss.
  sel_mat <- if (dir == "max") -ebic_col_mat else ebic_col_mat
  B_final            <- matrix(0, p, K)
  best_alpha_per_col <- rep(NA_real_, K)
  for (k in seq_len(K)) {
    ai_best <- which.min(sel_mat[, k])
    if (!is.null(B_list[[ai_best]]))
      B_final[, k] <- B_list[[ai_best]][, k]
    best_alpha_per_col[k] <- alpha_grid[ai_best]
  }

  list(B                  = B_final,
       r2_mat             = r2_mat,
       ebic_col_mat       = ebic_col_mat,
       best_alpha_per_col = best_alpha_per_col)
}

# ── MVEnet: alpha_grid sweeps the group / ridge split ─────────────────────────
#
# Penalty (Omega = I):
#   lambda_g * sum_j ||B_j||_2  +  (lambda_r/2) * ||B||_F^2
#
# Alpha parameterisation (mirrors glmnet mgaussian):
#   lambda_g = alpha * lambda_total   (group lasso fraction)
#   lambda_r = (1-alpha) * lambda_total (ridge fraction)
#
# For each alpha, joint EBIC selects the best lambda_total.
# Final B is assembled per column by R²_app.
#
# alpha_grid default c(0, 0.5, 1):
#   alpha=1 → pure group lasso (no ridge)
#   alpha=0 → pure ridge       (no group penalty)

ebic_grid_search_mvenet <- function(R, C, S, n,
                                     alpha_grid  = c(0, 0.5, 1),
                                     nlambda     = 50,
                                     lmin_ratio  = 0.01,
                                     gamma       = 1.0,
                                     criterion   = c("ebic", "bic", "aic",
                                                     "lassosum_score",
                                                     "pseudo_r2_hybrid",
                                                     "pseudo_r2_strict"),
                                     criterion_args = list(),
                                     df_method   = "row",
                                     verbose     = FALSE) {
  criterion <- match.arg(criterion)
  p <- nrow(C); K <- ncol(C)
  ltot_max  <- lambda_max_group(C)
  ltot_grid <- build_lambda_grid(ltot_max, nlambda, lmin_ratio)
  full_args  <- c(criterion_args, list(df_method = df_method))

  B_list          <- vector("list", length(alpha_grid))
  best_ebic_vec   <- rep(Inf,  length(alpha_grid))
  best_params_vec <- vector("list", length(alpha_grid))

  for (ai in seq_along(alpha_grid)) {
    alpha   <- alpha_grid[ai]
    best_B  <- matrix(0, p, K)
    best_eb <- Inf
    best_par <- list(lambda_g = 0, lambda_r = ltot_max)

    for (ltot in ltot_grid) {
      params <- list(lambda_g = alpha * ltot,
                     lambda_r = (1 - alpha) * ltot)
      res <- .ebic_fit(fit_mvenet, R, C, S, n, params, gamma,
                       criterion, criterion_args, df_method)
      if (verbose)
        cat(sprintf("  MVEnet α=%.2f ltot=%.5f  EBIC=%8.1f  R2=%.3f\n",
                    alpha, ltot, res$ebic, res$mean_r2))
      if (!is.null(res$B) && res$ebic < best_eb) {
        best_eb  <- res$ebic
        best_B   <- res$B
        best_par <- params
      }
    }

    B_list[[ai]]          <- best_B
    best_ebic_vec[ai]     <- best_eb
    best_params_vec[[ai]] <- best_par
  }

  bi  <- which.min(best_ebic_vec)
  asm <- if (criterion == "pseudo_r2_strict") {
    list(B = B_list[[bi]] %||% matrix(0, p, K),
         r2_mat = NULL, ebic_col_mat = NULL,
         best_alpha_per_col = rep(alpha_grid[bi], K))
  } else {
    .per_col_assembly(B_list, alpha_grid, R, C, S, n, gamma,
                      criterion, full_args)
  }

  list(B                   = asm$B,
       r2_mat              = asm$r2_mat,
       ebic_col_mat        = asm$ebic_col_mat,
       best_alpha_per_col  = asm$best_alpha_per_col,
       B_per_alpha         = B_list,
       best_ebic_per_alpha = best_ebic_vec,
       best_params         = best_params_vec[[bi]])
}

# ── SparseGroup: alpha_grid sweeps sparse/ridge; inner mix sweeps group/element ─
#
# Penalty (Omega estimated from S):
#   lambda_g * sum_j||B_j||_2  +  lambda_s * ||B||_1  +  (lambda_r/2)*||B||_F^2
#
# Alpha parameterisation:
#   lambda_r = (1-alpha) * lambda_total             (ridge fraction)
#   lambda_g = alpha * lambda_total * (1 - frac)    (group share of sparse part)
#   lambda_s = alpha * lambda_total * frac           (element share of sparse part)
# where frac ∈ mix_fracs = n_mixes equally-spaced values in (0,1).
#
# For alpha=0 the inner frac loop is skipped (lambda_g = lambda_s = 0, ridge only).
# For each alpha, joint EBIC selects the best (lambda_total, frac).
# Final B is assembled per column by R²_app.

ebic_grid_search_sg <- function(R, C, S, n,
                                 alpha_grid  = c(0, 0.5, 1),
                                 n_mixes     = 3,
                                 nlambda     = 30,
                                 lmin_ratio  = 0.01,
                                 gamma       = 1.0,
                                 criterion   = c("ebic", "bic", "aic"),
                                 df_method   = "row",
                                 verbose     = FALSE) {
  criterion <- match.arg(criterion)
  p <- nrow(C); K <- ncol(C)
  ltot_max  <- lambda_max_group(C)
  ltot_grid <- build_lambda_grid(ltot_max, nlambda, lmin_ratio)
  mix_fracs <- seq(0, 1, length.out = n_mixes + 2L)[seq.int(2L, n_mixes + 1L)]

  B_list          <- vector("list", length(alpha_grid))
  best_ebic_vec   <- rep(Inf,  length(alpha_grid))
  best_params_vec <- vector("list", length(alpha_grid))

  for (ai in seq_along(alpha_grid)) {
    alpha   <- alpha_grid[ai]
    best_B  <- matrix(0, p, K)
    best_eb <- Inf
    best_par <- list(lambda_g = 0, lambda_s = 0, lambda_r = ltot_max)

    fracs_to_try <- if (alpha == 0) 0 else mix_fracs

    for (ltot in ltot_grid) {
      for (frac in fracs_to_try) {
        params <- list(lambda_g = alpha * ltot * (1 - frac),
                       lambda_s = alpha * ltot * frac,
                       lambda_r = (1 - alpha) * ltot)
        res <- .ebic_fit(fit_sparse_group, R, C, S, n, params, gamma,
                         criterion, list(), df_method)
        if (verbose)
          cat(sprintf("  SG α=%.2f ltot=%.5f frac=%.2f  EBIC=%8.1f  R2=%.3f\n",
                      alpha, ltot, frac, res$ebic, res$mean_r2))
        if (!is.null(res$B) && res$ebic < best_eb) {
          best_eb  <- res$ebic
          best_B   <- res$B
          best_par <- params
        }
      }
    }

    B_list[[ai]]          <- best_B
    best_ebic_vec[ai]     <- best_eb
    best_params_vec[[ai]] <- best_par
  }

  asm <- .per_col_assembly(B_list, alpha_grid, R, C, S, n, gamma,
                           criterion, list(df_method = df_method))
  bi  <- which.min(best_ebic_vec)

  list(B                   = asm$B,
       r2_mat              = asm$r2_mat,
       ebic_col_mat        = asm$ebic_col_mat,
       best_alpha_per_col  = asm$best_alpha_per_col,
       B_per_alpha         = B_list,
       best_ebic_per_alpha = best_ebic_vec,
       best_params         = best_params_vec[[bi]])
}

# ── MRCE: same as SG + fixed graphical lasso on residual Omega ────────────────
#
# Alpha and n_mixes parameterisation are identical to SG.
# lambda_omega is fixed independently of alpha (mild off-diagonal regularisation
# on the residual precision matrix Omega; does not participate in isoform mixing).
#
# Tip: lambda_omega = NULL uses 10% of the off-diagonal magnitude of S.

ebic_grid_search_mrce <- function(R, C, S, n,
                                   alpha_grid   = c(0, 0.5, 1),
                                   lambda_omega = NULL,
                                   n_mixes      = 3,
                                   nlambda      = 20,
                                   lmin_ratio   = 0.01,
                                   gamma        = 1.0,
                                   criterion    = c("ebic", "bic", "aic"),
                                   df_method    = "row",
                                   return_candidates = FALSE,
                                   verbose      = FALSE) {
  criterion <- match.arg(criterion)
  p <- nrow(C); K <- ncol(C)
  ltot_max  <- lambda_max_group(C)
  ltot_grid <- build_lambda_grid(ltot_max, nlambda, lmin_ratio)
  mix_fracs <- seq(0, 1, length.out = n_mixes + 2L)[seq.int(2L, n_mixes + 1L)]
  lo        <- if (is.null(lambda_omega)) lambda_max_omega(S) * 0.1 else lambda_omega

  B_list          <- vector("list", length(alpha_grid))
  best_ebic_vec   <- rep(Inf,  length(alpha_grid))
  best_params_vec <- vector("list", length(alpha_grid))
  # Every fitted B across the FULL (alpha × ltot × frac) grid, for an oracle
  # (best-by-test-r2) pick in the benchmark layer. Opt-in: only kept when asked.
  cand_list       <- if (return_candidates) list() else NULL

  for (ai in seq_along(alpha_grid)) {
    alpha   <- alpha_grid[ai]
    best_B  <- matrix(0, p, K)
    best_eb <- Inf
    best_par <- list(lambda_g = 0, lambda_s = 0,
                     lambda_r = ltot_max, lambda_omega = lo)

    fracs_to_try <- if (alpha == 0) 0 else mix_fracs

    for (ltot in ltot_grid) {
      for (frac in fracs_to_try) {
        params <- list(lambda_g     = alpha * ltot * (1 - frac),
                       lambda_s     = alpha * ltot * frac,
                       lambda_r     = (1 - alpha) * ltot,
                       lambda_omega = lo)
        res <- .ebic_fit(fit_mrce, R, C, S, n, params, gamma,
                         criterion, list(), df_method)
        if (verbose)
          cat(sprintf("  MRCE α=%.2f ltot=%.5f frac=%.2f lo=%.4f  EBIC=%8.1f  R2=%.3f\n",
                      alpha, ltot, frac, lo, res$ebic, res$mean_r2))
        if (return_candidates && !is.null(res$B))
          cand_list[[length(cand_list) + 1L]] <- res$B
        if (!is.null(res$B) && res$ebic < best_eb) {
          best_eb  <- res$ebic
          best_B   <- res$B
          best_par <- params
        }
      }
    }

    B_list[[ai]]          <- best_B
    best_ebic_vec[ai]     <- best_eb
    best_params_vec[[ai]] <- best_par
  }

  asm <- .per_col_assembly(B_list, alpha_grid, R, C, S, n, gamma,
                           criterion, list(df_method = df_method))
  bi  <- which.min(best_ebic_vec)

  list(B                   = asm$B,
       r2_mat              = asm$r2_mat,
       ebic_col_mat        = asm$ebic_col_mat,
       best_alpha_per_col  = asm$best_alpha_per_col,
       B_per_alpha         = B_list,
       best_ebic_per_alpha = best_ebic_vec,
       best_params         = best_params_vec[[bi]],
       B_candidates        = cand_list)
}

# ── SparseGroup: explicit (lambda_g × lambda_s) grid, fixed lambda_r ─────────
#
# Sweeps all combinations of lambda_g_vals × lambda_s_vals with lambda_r fixed.
# Selects the combination with the lowest joint EBIC, then assembles B per
# column using per-column EBIC (same .per_col_assembly logic as ebic_grid_search_sg).

ebic_grid_search_sg_explicit <- function(R, C, S, n,
                                          lambda_g_vals = c(0.3, 0.2, 0.05, 0.01, 0.002),
                                          lambda_s_vals = c(0),
                                          lambda_r_vals = c(0.1, 0.01, 0.001),
                                          gamma         = 1.0,
                                          criterion     = c("ebic", "bic", "aic",
                                                            "lassosum_score",
                                                            "pseudo_r2_hybrid",
                                                            "pseudo_r2_strict"),
                                          criterion_args = list(),
                                          df_method     = "row",
                                          max_nz_frac   = 1.0,
                                          omega_method  = c("shrink_invert", "identity"),
                                          verbose       = FALSE) {
  criterion    <- match.arg(criterion)
  omega_method <- match.arg(omega_method)
  p <- nrow(C); K <- ncol(C)
  max_nz       <- ceiling(max_nz_frac * p)
  full_args    <- c(criterion_args, list(df_method = df_method))
  grid <- expand.grid(lambda_g = lambda_g_vals,
                      lambda_s = lambda_s_vals,
                      lambda_r = lambda_r_vals,
                      stringsAsFactors = FALSE)

  B_list      <- vector("list", nrow(grid))
  ebic_vec    <- rep(Inf, nrow(grid))

  for (i in seq_len(nrow(grid))) {
    params <- list(lambda_g = grid$lambda_g[i],
                   lambda_s = grid$lambda_s[i],
                   lambda_r = grid$lambda_r[i],
                   omega_method = omega_method)
    res <- .ebic_fit(fit_sparse_group, R, C, S, n, params, gamma,
                     criterion, criterion_args, df_method)
    nz_i <- if (!is.null(res$B)) sum(apply(abs(res$B) > 1e-8, 1, any)) else 0L
    if (nz_i > max_nz) res$ebic <- Inf
    B_list[[i]] <- res$B
    ebic_vec[i] <- res$ebic
    if (verbose)
      cat(sprintf("  SG_explicit lg=%.4f ls=%.4f lr=%.4f  nz=%3d  %s=%8.1f  R2=%.3f\n",
                  grid$lambda_g[i], grid$lambda_s[i], grid$lambda_r[i],
                  nz_i, toupper(criterion), res$ebic, res$mean_r2))
  }

  combo_labels <- paste0("lg=", grid$lambda_g, "_ls=", grid$lambda_s, "_lr=", grid$lambda_r)
  bi  <- which.min(ebic_vec)
  asm <- if (criterion == "pseudo_r2_strict") {
    list(B = B_list[[bi]] %||% matrix(0, p, K),
         r2_mat = NULL, ebic_col_mat = NULL,
         best_alpha_per_col = rep(combo_labels[bi], K))
  } else {
    .per_col_assembly(B_list, combo_labels, R, C, S, n, gamma,
                      criterion, full_args)
  }

  list(B                   = asm$B,
       r2_mat              = asm$r2_mat,
       ebic_col_mat        = asm$ebic_col_mat,
       best_alpha_per_col  = asm$best_alpha_per_col,
       B_per_combo         = B_list,
       best_ebic_per_combo = ebic_vec,
       best_params         = as.list(grid[bi, ]),
       grid                = grid)
}

# ── SparseGroup decoupled: Stage 1 global support, Stage 2 per-column refine ──
#
# Stage 1 — Global support selection:
#   For each (lambda_g, lambda_s), run sparse-group FISTA on the full p SNPs
#   and define active set A = rows of B with any |entry| > 0.
#
# Stage 2 — Per-column refinement (independent across K isoforms):
#   For each (lambda_refine, alpha) in s2_grid, fit elastic net column-by-column
#   on (R[A,A], C[A,k]). Each isoform picks the (lambda_refine, alpha) that
#   minimises per-column EBIC_k = n*log(resid_var_k) + pen_per_df * df_k.
#
# Outer winner:
#   Assembled B's from all Stage-1 candidates compared by full joint EBIC.
#   The best Stage-1 winner and its per-column choices are returned.
#
# Returns per_col_choice: data.frame(k, lambda_refine, alpha, df_col, ebic_col)
# so callers can audit per-isoform heterogeneity.

ebic_grid_search_sg_decoupled <- function(R, C, S, n,
                                           lambda_g_vals      = c(0.20, 0.10, 0.05, 0.01, 0.002, 0.001),
                                           lambda_s_vals      = c(0),
                                           lambda_r           = 0.001,
                                           lambda_refine_vals = c(0.2, 0.1, 0.05, 0.01, 0.001),
                                           alpha_refine       = c(0, 0.5, 1.0),
                                           gamma              = 1.0,
                                           df_method          = "row",
                                           criterion          = "ebic",
                                           omega_method       = c("shrink_invert", "identity"),
                                           solver             = c("fista", "cd"),
                                           return_candidates  = FALSE,
                                           verbose            = FALSE) {
  omega_method <- match.arg(omega_method)
  solver       <- match.arg(solver)
  p <- nrow(C); K <- ncol(C)

  # When return_candidates=TRUE, collect EVERY joint (stage-1 × stage-2) fitted
  # B (the full grid — e.g. 6 lambda_g × 15 (lambda_refine,alpha) = 90), so a
  # caller with held-out data can form a true oracle over the whole grid. These
  # B's are already fitted internally (then discarded after per-column EBIC
  # assembly), so collecting them adds no extra fits. Opt-in keeps the default
  # return shape byte-identical for existing callers / the regression gate.
  joint_candidates <- if (return_candidates) list() else NULL

  # Selection criterion.  criterion == "ebic" keeps the original inline EBIC
  # path byte-identical (regression-gated); any other criterion routes the
  # per-column Stage-2 choice and the outer Stage-1 winner through
  # eval_criterion().  Comparison is always normalised to "lower = better".
  crit_dir <- CRITERION_TABLE[[criterion]]$direction
  if (is.null(crit_dir))
    stop(sprintf("Unknown criterion '%s' for sg_decoupled.", criterion))
  # Joint score for outer Stage-1 winner selection (lower = better).
  .dec_joint_min <- function(B) {
    if (criterion == "ebic") {
      tryCatch(ebic_score(B, R, C, S, n, gamma = gamma,
                          df_method = df_method)$ebic,
               error = function(e) Inf)
    } else {
      sc <- tryCatch(
        eval_criterion(criterion, B, R, C, S, n, list(gamma = gamma))$score,
        error = function(e) NA_real_)
      if (is.na(sc)) Inf else if (crit_dir == "max") -sc else sc
    }
  }

  s1_grid <- expand.grid(lambda_g = lambda_g_vals,
                         lambda_s = lambda_s_vals,
                         stringsAsFactors = FALSE)
  s2_grid <- expand.grid(lambda_refine = lambda_refine_vals,
                         alpha         = alpha_refine,
                         stringsAsFactors = FALSE)

  # Per-column EBIC penalty: log(p) reflects p candidate SNPs per column.
  # The outer joint EBIC uses log(p*K) via ebic_score.
  pen_per_df_col <- log(n) + 2 * gamma * log(p)

  B_per_s1            <- vector("list", nrow(s1_grid))
  ebic_per_s1         <- rep(Inf, nrow(s1_grid))
  per_col_choice_list <- vector("list", nrow(s1_grid))

  for (i in seq_len(nrow(s1_grid))) {
    lg <- s1_grid$lambda_g[i]; ls <- s1_grid$lambda_s[i]

    # ── Stage 1: global group/sparse-group on full p ──────────────────────────
    res1 <- tryCatch(
      fit_sparse_group(R, C, S, n,
                        lambda_g = lg, lambda_s = ls, lambda_r = lambda_r,
                        omega_method = omega_method),
      error = function(e) list(B = matrix(0, p, K))
    )
    active <- which(apply(abs(res1$B) > 1e-8, 1, any))

    if (length(active) == 0L) {
      B_per_s1[[i]] <- matrix(0, p, K)
      ebic_per_s1[i] <- .dec_joint_min(B_per_s1[[i]])
      if (return_candidates)
        joint_candidates[[length(joint_candidates) + 1L]] <- matrix(0, p, K)
      per_col_choice_list[[i]] <- data.frame(
        k             = seq_len(K),
        lambda_refine = NA_real_,
        alpha         = NA_real_,
        df_col        = 0L,
        ebic_col      = Inf
      )
      next
    }

    # ── Stage 2: all (lambda_refine, alpha) refits on the active set ──────────
    R_act <- R[active, active, drop = FALSE]
    C_act <- C[active,       , drop = FALSE]
    n_act <- length(active)

    B_per_s2 <- vector("list", nrow(s2_grid))
    # FISTA fast path needs Omega=I_K; same math as K independent EN col solves
    # (Omega=I makes the smooth part column-separable; lambda_g=0 disables the
    # group prox, leaving element-wise soft-threshold = lasso prox).
    Omega_K <- if (solver == "fista") diag(K) else NULL
    for (j in seq_len(nrow(s2_grid))) {
      lr <- s2_grid$lambda_refine[j]; al <- s2_grid$alpha[j]
      ll1 <- lr * al; ll2 <- lr * (1 - al)
      if (ll1 == 0) {
        # Pure-ridge fast path: same closed-form for both solvers.
        B2_act <- tryCatch(
          solve(R_act + ll2 * diag(n_act), C_act),
          error = function(e) {
            tmp <- matrix(0, n_act, K)
            for (k in seq_len(K))
              tmp[, k] <- fit_elastic_net_col(R_act, C_act[, k],
                                               lambda_l1 = ll1, lambda_l2 = ll2)
            tmp
          }
        )
      } else if (solver == "fista") {
        # Vectorized: one FISTA solving K independent EN problems jointly.
        B2_act <- tryCatch(
          fit_sparse_group_fista(R_act, C_act, Omega_K,
                                  lambda_g = 0, lambda_s = ll1,
                                  lambda_r = ll2)$B,
          error = function(e) {
            tmp <- matrix(0, n_act, K)
            for (k in seq_len(K))
              tmp[, k] <- fit_elastic_net_col(R_act, C_act[, k],
                                               lambda_l1 = ll1, lambda_l2 = ll2)
            tmp
          }
        )
      } else {
        # Legacy: K serial coordinate-descent column fits. Kept for A/B parity.
        B2_act <- matrix(0, n_act, K)
        for (k in seq_len(K))
          B2_act[, k] <- fit_elastic_net_col(R_act, C_act[, k],
                                              lambda_l1 = ll1, lambda_l2 = ll2)
      }
      B_full <- matrix(0, p, K)
      B_full[active, ] <- B2_act
      B_per_s2[[j]] <- B_full
      if (return_candidates)
        joint_candidates[[length(joint_candidates) + 1L]] <- B_full
    }

    # ── Per-column assembly: each isoform picks its own (lr, alpha) ───────────
    # best_score_per_col is normalised to "lower = better" so the EBIC path is
    # byte-identical and other criteria (e.g. pseudo_r2_hybrid) reuse the loop.
    best_score_per_col <- rep(Inf, K)
    best_j_per_col     <- rep(NA_integer_, K)

    for (j in seq_len(nrow(s2_grid))) {
      Bj <- B_per_s2[[j]]
      if (criterion == "ebic") {
        RB        <- R %*% Bj
        resid_var <- diag(S) - 2 * colSums(C * Bj) + colSums(Bj * RB)
        df_col    <- colSums(abs(Bj) > 1e-8)
        score_col <- ifelse(
          resid_var > 0,
          n * log(pmax(resid_var, .Machine$double.eps)) + pen_per_df_col * df_col,
          Inf
        )
      } else {
        ev <- tryCatch(
          eval_criterion(criterion, Bj, R, C, S, n, list(gamma = gamma),
                         mode = "per_col"),
          error = function(e) NULL)
        sc <- if (is.null(ev)) rep(NA_real_, K) else ev$score
        # normalise to lower = better; NA -> worst
        score_col <- if (crit_dir == "max") -sc else sc
        score_col[is.na(score_col)] <- Inf
      }
      better <- score_col < best_score_per_col
      best_score_per_col[better] <- score_col[better]
      best_j_per_col[better]     <- j
    }

    # Assemble winner B from per-column choices
    B_assembled <- matrix(0, p, K)
    pc <- data.frame(
      k             = seq_len(K),
      lambda_refine = rep(NA_real_, K),
      alpha         = rep(NA_real_, K),
      df_col        = rep(0L, K),
      ebic_col      = best_score_per_col   # criterion score, normalised lower=better
    )
    for (k in seq_len(K)) {
      if (!is.na(best_j_per_col[k])) {
        B_assembled[, k]    <- B_per_s2[[best_j_per_col[k]]][, k]
        pc$lambda_refine[k] <- s2_grid$lambda_refine[best_j_per_col[k]]
        pc$alpha[k]         <- s2_grid$alpha[best_j_per_col[k]]
        pc$df_col[k]        <- sum(abs(B_assembled[, k]) > 1e-8)
      }
    }

    B_per_s1[[i]] <- B_assembled
    per_col_choice_list[[i]] <- pc

    # Outer joint criterion: compare across Stage-1 candidates (lower = better)
    ebic_per_s1[i] <- .dec_joint_min(B_assembled)

    if (verbose)
      cat(sprintf(
        "  SG_dec(lg=%.4f, ls=%.4f)  active=%d  EBIC_joint=%8.1f  alpha_med=%.2f\n",
        lg, ls, n_act, ebic_per_s1[i],
        stats::median(pc$alpha, na.rm = TRUE)))
  }

  bi <- which.min(ebic_per_s1)

  out <- list(
    B                        = B_per_s1[[bi]],
    best_ebic                = ebic_per_s1[bi],
    best_ebic_per_combo      = ebic_per_s1,
    best_params              = as.list(s1_grid[bi, ]),
    per_col_choice           = per_col_choice_list[[bi]],
    per_col_choice_per_combo = per_col_choice_list,
    B_per_combo              = B_per_s1,
    grid                     = s1_grid,
    s2_grid                  = s2_grid
  )
  # Opt-in: full joint (stage-1 × stage-2) candidate B's for an oracle pick.
  if (return_candidates) out$B_joint_candidates <- joint_candidates
  out
}

# ── Univariate: per-column elastic net (no alpha concept; already per-col) ────

ebic_grid_search_univariate <- function(R, C, S, n,
                                         lambda_vals = c(0.2, 0.1, 0.05, 0.01, 0.001),
                                         alpha       = 0.5,
                                         gamma       = 1.0,
                                         df_method   = "element",
                                         solver      = c("fista", "cd"),
                                         verbose     = FALSE,
                                         return_candidates = FALSE,
                                         nlambda     = NULL,    # deprecated, ignored
                                         lmin_ratio  = NULL) {  # deprecated, ignored
  solver <- match.arg(solver)
  # Fixed elastic-net grid, matched to SG_decoupled's Stage-2 parameterisation:
  # one λ per grid point, split into (L1, L2) by a FIXED alpha (default 0.5), so
  # L2 is never hand-tuned — it is pinned to (1 - alpha) of the same λ. The old
  # data-adaptive pure-L1 path (λ_max(C) × lmin_ratio, nlambda points, L2=1e-3)
  # is retired; nlambda/lmin_ratio remain only so legacy callers don't error.
  if (!is.null(nlambda) || !is.null(lmin_ratio))
    warning("ebic_grid_search_univariate: nlambda/lmin_ratio are deprecated and ",
            "ignored; the grid is now `lambda_vals` with fixed `alpha`.")

  best_ebic   <- Inf
  best_params <- list(lambda = lambda_vals[1], alpha = alpha,
                      lambda_l1 = lambda_vals[1] * alpha,
                      lambda_l2 = lambda_vals[1] * (1 - alpha))
  best_B      <- matrix(0, nrow(C), ncol(C))
  # Optional candidate pool: each grid point's whole-B fit, for downstream
  # selection on a held-out set (e.g. validation tuning). NULL B's skipped.
  candidates  <- if (return_candidates) list() else NULL

  for (lam in lambda_vals) {
    ll1 <- lam * alpha; ll2 <- lam * (1 - alpha)
    params <- list(lambda_l1 = ll1, lambda_l2 = ll2, solver = solver)
    res <- .ebic_fit(fit_univariate_en, R, C, S, n, params, gamma,
                     "ebic", list(), df_method)
    if (verbose)
      cat(sprintf("  EN lambda=%.5f (l1=%.5f,l2=%.5f)  EBIC=%8.1f  R2=%.3f\n",
                  lam, ll1, ll2, res$ebic, res$mean_r2))
    if (return_candidates && !is.null(res$B))
      candidates[[length(candidates) + 1L]] <- res$B
    if (!is.null(res$B) && res$ebic < best_ebic) {
      best_ebic   <- res$ebic
      best_params <- list(lambda = lam, alpha = alpha,
                          lambda_l1 = ll1, lambda_l2 = ll2)
      best_B      <- res$B
    }
  }

  list(B = best_B, best_params = best_params, best_ebic = best_ebic,
       B_candidates = candidates)
}

# ══════════════════════════════════════════════════════════════════════════════
# MVSuSiE_SR with criterion-selected stage-2 ridge λ
# ══════════════════════════════════════════════════════════════════════════════
#
# Two-stage, like fit_mvsusie_select_ridge(), but the stage-2 ridge λ is no
# longer fixed (lambda_c) or GCV-picked — it is chosen on a grid by a SELECTION
# CRITERION (ebic / bic / aic / pseudo_r2_hybrid), so MVSuSiE_SR can be compared
# head-to-head with the other criterion-tunable models.
#
# Stage 1 (mvsusie credible-set selection) is run ONCE; the candidate ridge fits
# over `lambda_r_vals` are built ONCE and shared across all `criteria`, so asking
# for all four criteria costs one mvsusie fit, not four.
#
# λ convention matches fit_mvsusie_select_ridge: the effective ridge penalty is
# lambda_r * mean(diag(R_A)).
#
# Returns:
#   list(picks = <named-by-criterion list of list(B, lambda_r, score, ...)>,
#        B_candidates = <list of p×K B's over the ridge-λ grid>,
#        selected, source)
# B_candidates lets the caller form an oracle (best-by-held-out-r2) pick.
ebic_grid_search_mvsusie_ridge <- function(R, C, S = NULL, n,
                                           L            = 20L,
                                           min_abs_corr = 0.5,
                                           lambda_r_vals = 10^seq(-4, 0, length.out = 9),
                                           criteria = c("ebic", "bic", "aic",
                                                        "pseudo_r2_hybrid"),
                                           gamma = 0.5,
                                           ...) {
  p <- nrow(C); K <- ncol(C)
  zeroB <- matrix(0, p, K)

  # ── Stage 1: mvsusie credible-set support (once) ──────────────────────────
  mv <- tryCatch(
    fit_mvsusie(R, C, S, n, L = L, pip_threshold = 0, return_raw = TRUE),
    error = function(e) NULL)
  pip <- if (!is.null(mv)) mv$pip else NULL
  raw <- if (!is.null(mv)) mv$raw else NULL
  sel <- .extract_mvsusie_cs(raw, p, L, pip, R, min_abs_corr)
  A   <- sel$selected

  if (length(A) < 1L) {
    out <- lapply(criteria, function(cr)
      list(B = zeroB, lambda_r = NA_real_, score = NA_real_,
           selected = A, source = sel$source))
    names(out) <- criteria
    return(list(picks = out, B_candidates = list(zeroB),
                selected = A, source = sel$source))
  }

  # ── Candidate ridge fits on the selected support (shared across criteria) ──
  R_A <- R[A, A, drop = FALSE]
  C_A <- C[A, ,  drop = FALSE]
  s_d <- mean(diag(R_A))
  IA  <- diag(length(A))
  cand_B <- lapply(lambda_r_vals, function(lr) {
    lam <- lr * s_d
    B <- matrix(0, p, K)
    for (k in seq_len(K)) B[A, k] <- solve(R_A + lam * IA, C_A[, k])
    B
  })

  # ── Score each candidate under each criterion; pick best per criterion ─────
  out <- lapply(criteria, function(cr) {
    dir  <- CRITERION_TABLE[[cr]]$direction
    best_score <- if (dir == "min") Inf else -Inf
    best_i     <- 1L
    for (i in seq_along(lambda_r_vals)) {
      sc <- tryCatch(
        eval_criterion(cr, cand_B[[i]], R, C, S, n, list(gamma = gamma))$score,
        error = function(e) if (dir == "min") Inf else -Inf)
      better <- if (dir == "min") sc < best_score else sc > best_score
      if (isTRUE(better)) { best_score <- sc; best_i <- i }
    }
    list(B = cand_B[[best_i]], lambda_r = lambda_r_vals[best_i] * s_d,
         score = best_score, selected = A, source = sel$source)
  })
  names(out) <- criteria
  # `picks` = criterion-selected fits (one per criterion); `B_candidates` = the
  # full ridge-λ grid of candidate B's, for an oracle (best-by-test-r2) pick.
  list(picks = out, B_candidates = cand_B, selected = A, source = sel$source)
}
