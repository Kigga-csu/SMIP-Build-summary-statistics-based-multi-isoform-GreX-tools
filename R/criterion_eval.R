# criterion_eval.R — selection-criterion registry + unified dispatcher
#
# Replaces the hardcoded if/else over criterion strings in grid_search.R with a
# registry that carries optimization direction (min|max) so callers never need
# the `-pseudo_r2` negation hack.
#
# ic group (ebic|bic|aic) wraps the existing ebic_score(). ss group:
# lassosum_score (M2) + pseudo_r2_hybrid (M3) dispatch to pseudo_validation.R;
# pseudo_r2_strict (M4) is registered for direction lookup but still raises a
# clear not-yet-implemented error until M4.
#
# Authoritative design:
#   docs/superpowers/specs/2026-05-16-summary-stat-selection-design.md  (§5)
#
# Provides:
#   CRITERION_TABLE        — named list registry
#   criterion_direction()  — "min" | "max" for a criterion
#   eval_criterion()       — unified scoring entry point

if (!exists("%||%")) {
  `%||%` <- function(a, b) if (is.null(a)) b else a
}

# ── Registry ──────────────────────────────────────────────────────────────────

CRITERION_TABLE <- list(
  ebic             = list(direction = "min", group = "ic"),
  bic              = list(direction = "min", group = "ic"),
  aic              = list(direction = "min", group = "ic"),
  lassosum_score   = list(direction = "max", group = "ss"),
  pseudo_r2_hybrid = list(direction = "max", group = "ss"),
  pseudo_r2_strict = list(direction = "max", group = "ss")
)

criterion_direction <- function(criterion) {
  entry <- CRITERION_TABLE[[criterion]]
  if (is.null(entry))
    stop(sprintf("Unknown criterion '%s'. Known: %s",
                 criterion, paste(names(CRITERION_TABLE), collapse = ", ")))
  entry$direction
}

# ── ic group: wrap ebic_score ─────────────────────────────────────────────────
#
# Scalar mode mirrors ebic_score() exactly. per_col mode mirrors the per-column
# formula in grid_search.R::.per_col_assembly so M5 can swap it in unchanged:
#   ebic_k = n*log(sig2_k) + pen_per_df * df_k,  sig2_k <= 0 -> Inf
#   pen_per_df = ebic: log(n)+2*gamma*log(p) | bic: log(n) | aic: 2

.eval_ic <- function(criterion, B, R, C, S, n, args, mode) {
  gamma     <- args$gamma     %||% 1.0
  df_method <- args$df_method %||% "element"
  p <- nrow(B); K <- ncol(B)

  if (mode == "scalar") {
    es <- ebic_score(B, R, C, S, n, gamma = gamma,
                     df_method = df_method, criterion = criterion)
    return(list(score = es$ebic, df = es$df,
                aux = list(mean_r2 = es$mean_r2, log_det = es$log_det,
                           direction = "min")))
  }

  # per_col
  Sigma_E <- residual_covariance(B, R, C, S)
  sig2_k  <- diag(Sigma_E)
  df_k    <- colSums(abs(B) > 1e-8)
  pen_per_df <- switch(criterion,
    "ebic" = log(n) + 2 * gamma * log(p),
    "bic"  = log(n),
    "aic"  = 2
  )
  score_k <- rep(Inf, K)
  valid <- sig2_k > 0
  score_k[valid] <- n * log(sig2_k[valid]) + pen_per_df * df_k[valid]
  total_var <- pmax(diag(S), 1e-12)
  r2_k <- pmax(0, pmin(1, 1 - sig2_k / total_var))
  list(score = score_k, df = df_k,
       aux = list(mean_r2 = mean(r2_k), r2_per_col = r2_k, direction = "min"))
}

# ── ss group ──────────────────────────────────────────────────────────────────
#
# M2 (lassosum_score) and M3 (pseudo_r2_hybrid) dispatch to pseudo_validation.R.
# Scalar mode returns the per-column mean (primary selection signal, spec §2.5);
# aux carries the joint form and the K-vector for the calibration study.
# pseudo_r2_strict (M4) is registered but not yet implemented.

.eval_ss <- function(criterion, B, R, C, S, n, args, mode) {
  if (criterion == "pseudo_r2_strict")
    stop("Criterion 'pseudo_r2_strict' is not selectable via eval_criterion ",
         "(it needs the fit_fn to refit per draw). pumas_refit() is ",
         "implemented; the grid-search wiring is M5. See ",
         "docs/superpowers/specs/2026-05-16-summary-stat-selection-design.md")

  res <- switch(criterion,
    "lassosum_score"   = lassosum_score(B, R, C, S, n,
                                        shrink = args$shrink %||% TRUE),
    "pseudo_r2_hybrid" = pseudo_r2_hybrid(B, R, C, S, n)
  )

  df <- sum(abs(B) > 1e-8)
  aux <- list(direction = "max",
              joint      = res$joint,
              r2_per_col = res$per_col,
              mean_r2    = if (criterion == "pseudo_r2_hybrid")
                             res$per_col_mean else NA_real_)

  if (mode == "per_col")
    return(list(score = res$per_col, df = colSums(abs(B) > 1e-8), aux = aux))

  list(score = res$per_col_mean, df = df, aux = aux)
}

# ── Public dispatcher ─────────────────────────────────────────────────────────
#
# eval_criterion(criterion, B, R, C, S, n, args = list(),
#                mode = c("scalar","per_col"))
#   -> list(score, df, aux = list(mean_r2, direction, ...))
#
# `score` is always in the criterion's natural orientation (ic: lower better;
# ss: higher better). Callers use criterion_direction() to normalize.

eval_criterion <- function(criterion, B, R, C, S, n,
                           args = list(),
                           mode = c("scalar", "per_col")) {
  mode  <- match.arg(mode)
  entry <- CRITERION_TABLE[[criterion]]
  if (is.null(entry))
    stop(sprintf("Unknown criterion '%s'. Known: %s",
                 criterion, paste(names(CRITERION_TABLE), collapse = ", ")))

  if (entry$group == "ic")
    return(.eval_ic(criterion, B, R, C, S, n, args, mode))

  .eval_ss(criterion, B, R, C, S, n, args, mode)
}
