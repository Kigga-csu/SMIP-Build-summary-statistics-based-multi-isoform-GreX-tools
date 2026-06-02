# benchmark/pumas_univariate_control.R
# Pre-experiment: original univariate (K=1) PUMAS-strict overfitting control.
# See docs/superpowers/plans/2026-05-18-pumas-univariate-control.md
# Does NOT modify the approved spec or R/grid_search.R.

.PUC_ROOT <- local({
  # resolve relative to THIS file, not the working directory
  .self <- NULL
  for (.i in rev(seq_len(sys.nframe()))) {
    .of <- sys.frame(.i)$ofile
    if (!is.null(.of)) { .self <- .of; break }
  }
  if (is.null(.self)) {
    .ca <- commandArgs(FALSE)
    .m  <- grep("^--file=", .ca, value = TRUE)
    if (length(.m)) .self <- sub("^--file=", "", .m[1])
  }
  if (!is.null(.self)) {
    # <root>/benchmark/pumas_univariate_control.R -> <root>
    return(normalizePath(dirname(dirname(.self)), mustWork = FALSE))
  }
  # last resort: walk up from cwd until smipR.R is found
  d <- normalizePath(getwd(), mustWork = FALSE)
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})
source(file.path(.PUC_ROOT, "smipR.R"))

# 6 configs: h2 in {0.05, 0.01, 0.10} x p_causal in {0.01, 0.05}.
puc_configs <- function() {
  g <- expand.grid(h2 = c(0.05, 0.01, 0.10),
                   p_causal = c(0.01, 0.05),
                   KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  g$config <- seq_len(nrow(g))
  g[, c("config", "h2", "p_causal")]
}

# Elastic-net grid: L1 x L2 (both tunable). 6 x 4 = 24 combos.
puc_lambda_grid <- function() {
  l1 <- c(0.30, 0.15, 0.05, 0.01, 0.001, 1e-4)
  l2 <- c(0, 1e-3, 1e-2, 1e-1)
  g  <- expand.grid(lambda_l1 = l1, lambda_l2 = l2,
                     KEEP.OUT.ATTRS = FALSE)
  lapply(seq_len(nrow(g)),
         function(i) list(lambda_l1 = g$lambda_l1[i],
                          lambda_l2 = g$lambda_l2[i]))
}

# Build ONE fixed K=1 effect, then independent train & test sets sharing it.
# Mirrors the relevant slice of simulation.R::generate_data (K=1, p_shared=0).
puc_gen_train_test <- function(h2, p_causal, p, n_tr, n_te, seed,
                               rho = 0.6, block_size = 5) {
  set.seed(seed)
  K <- 1L
  sigma_e2 <- max(0, 1 - h2)                       # sigma_h = 0 in this experiment
  B <- simB_isotwas(p, K, p_causal, p_shared = 0, h2 = h2)   # p x 1, fixed

  X_tr <- ar1_block_genotypes(n_tr, p, rho, block_size)
  X_te <- ar1_block_genotypes(n_te, p, rho, block_size)
  E_tr <- matrix(rnorm(n_tr * K, sd = sqrt(sigma_e2)), n_tr, K)
  E_te <- matrix(rnorm(n_te * K, sd = sqrt(sigma_e2)), n_te, K)
  Y_tr_raw <- X_tr %*% B + E_tr
  Y_te_raw <- X_te %*% B + E_te

  # Standardise Y by TRAIN stats; apply same scaling to test (consistent B scale).
  y_mu <- mean(Y_tr_raw); y_sd <- stats::sd(Y_tr_raw); if (y_sd < 1e-10) y_sd <- 1
  Y_tr <- (Y_tr_raw - y_mu) / y_sd
  Y_te <- (Y_te_raw - y_mu) / y_sd
  B_true_std <- B / y_sd                            # p x 1, standardised truth

  ss <- compute_sufficient_stats(X_tr, matrix(Y_tr, ncol = 1))
  list(R = ss$R, C = ss$C, S = ss$S,
       B_true = B_true_std,
       X_tr = X_tr, Y_tr = as.numeric(Y_tr),     # for individual-level 5CV
       X_te = X_te, Y_te = as.numeric(Y_te),
       n_tr = as.integer(n_tr))
}

# Individual-level elastic net selected by genuine 5-fold CV on individuals
# (the "ideal" reference). SAME estimator (fit_univariate_en) and SAME (l1,l2)
# grid as the summary path — the only difference is real CV vs PUMAS pseudo-CV.
puc_indiv_5cv <- function(X_tr, Y_tr, grid, nfold = 5L, seed = 1L) {
  n <- nrow(X_tr)
  set.seed(seed)
  fold <- sample(rep_len(seq_len(nfold), n))
  cv_err <- vapply(grid, function(g) {
    e <- 0
    for (f in seq_len(nfold)) {
      tr <- which(fold != f); te <- which(fold == f)
      ss <- compute_sufficient_stats(X_tr[tr, , drop = FALSE],
                                     matrix(Y_tr[tr], ncol = 1))
      b  <- fit_univariate_en(ss$R, matrix(ss$C[, 1], ncol = 1),
                              n = length(tr),
                              lambda_l1 = g$lambda_l1,
                              lambda_l2 = g$lambda_l2)$B[, 1]
      yh <- as.numeric(X_tr[te, , drop = FALSE] %*% b)
      e  <- e + sum((Y_tr[te] - yh)^2)
    }
    e
  }, numeric(1))
  bg <- grid[[ which.min(cv_err) ]]
  ss <- compute_sufficient_stats(X_tr, matrix(Y_tr, ncol = 1))
  b_final <- fit_univariate_en(ss$R, matrix(ss$C[, 1], ncol = 1),
                               n = n,
                               lambda_l1 = bg$lambda_l1,
                               lambda_l2 = bg$lambda_l2)$B[, 1]
  list(B = matrix(b_final, ncol = 1), best = bg)
}

# Out-of-sample R^2 of a K=1 weight vector on held-out (X_te, Y_te).
# Y_te is already centred/scaled by train stats; predictor mean ~ 0.
puc_r2_oos <- function(B_est, X_te, Y_te) {
  yhat <- as.numeric(X_te %*% B_est)
  yc   <- Y_te - mean(Y_te)
  rc   <- yc - (yhat - mean(yhat))           # centred residual (no-intercept score)
  ss_tot <- sum(yc^2)
  if (ss_tot < 1e-12) return(0)
  1 - sum(rc^2) / ss_tot                      # zero model -> exactly 0
}

# Evaluate ONE lambda on a bundle: fit on train, score truth + strict.
puc_eval_one <- function(bundle, lam, strict_n_rep = 20L, strict_seed = 0L) {
  fit <- fit_univariate_en(bundle$R, bundle$C, bundle$S, bundle$n_tr,
                           lambda_l1 = lam$lambda_l1, lambda_l2 = lam$lambda_l2)
  B_est <- fit$B
  pr <- pumas_refit(fit_fn = fit_univariate_en,
                    R = bundle$R, C = bundle$C, S = bundle$S, n = bundle$n_tr,
                    n_rep = strict_n_rep, seed = strict_seed,
                    params = list(lambda_l1 = lam$lambda_l1,
                                  lambda_l2 = lam$lambda_l2))
  list(f1               = compute_f1(bundle$B_true, B_est),
       r2_oos           = puc_r2_oos(B_est, bundle$X_te, bundle$Y_te),
       strict_score     = pr$score,        # raw PUMAS scoring
       strict_score_std = pr$score_std,    # §5a weight-standardized scoring
       df               = sum(abs(B_est) > 1e-5))
}

# Within each (config, rep): rank-correlate strict vs r2_oos and vs f1 across
# lambda (>=3 finite points required). Average over reps -> one row per config.
puc_corr_by_config <- function(df) {
  rc <- function(x, y, method) {
    ok <- is.finite(x) & is.finite(y)
    if (sum(ok) < 3L) return(NA_real_)
    if (stats::sd(x[ok]) == 0 || stats::sd(y[ok]) == 0) return(NA_real_)
    suppressWarnings(stats::cor(x[ok], y[ok], method = method))
  }
  configs <- sort(unique(df$config))
  out <- lapply(configs, function(cf) {
    sub <- df[df$config == cf, ]
    reps <- sort(unique(sub$rep))
    per <- lapply(reps, function(rp) {
      s <- sub[sub$rep == rp, ]
      data.frame(
        tau_r2 = rc(s$strict_score, s$r2_oos, "kendall"),
        tau_f1 = rc(s$strict_score, s$f1,     "kendall"),
        rho_r2 = rc(s$strict_score, s$r2_oos, "spearman"),
        rho_f1 = rc(s$strict_score, s$f1,     "spearman"))
    })
    per <- do.call(rbind, per)
    data.frame(config = cf,
               tau_r2 = mean(per$tau_r2, na.rm = TRUE),
               tau_f1 = mean(per$tau_f1, na.rm = TRUE),
               rho_r2 = mean(per$rho_r2, na.rm = TRUE),
               rho_f1 = mean(per$rho_f1, na.rm = TRUE))
  })
  do.call(rbind, out)
}

# Verdict rule. Multivariate strict baseline (handoff §7): tau vs F1 ~ -0.44
# (negative). "Materially positive" threshold = +0.20.
puc_verdict <- function(summ) {
  thr <- 0.20
  m <- function(col) mean(summ[[col]], na.rm = TRUE)
  pos <- m("tau_f1") >= thr && m("tau_r2") >= thr &&
         m("rho_f1") >= thr && m("rho_r2") >= thr
  if (pos) {
    sprintf(paste0("VERDICT: univariate PUMAS-strict tracks truth ",
      "(mean tau_f1=%.2f, tau_r2=%.2f) while multivariate strict is negative ",
      "(handoff §7, ~-0.44) -> the overfitting is introduced by OUR ",
      "MULTIVARIATE EXTENSION. Proceed to staged ablation."),
      m("tau_f1"), m("tau_r2"))
  } else {
    sprintf(paste0("VERDICT: univariate PUMAS-strict does NOT materially ",
      "track truth (mean tau_f1=%.2f, tau_r2=%.2f) -> overfitting is a ",
      "REGIME / IDENTIFIABILITY property of weak-signal n~p summary stats, ",
      "NOT our extension. Extension exonerated."),
      m("tau_f1"), m("tau_r2"))
  }
}

# Resolve core count: explicit arg > env PUC_CORES > all detected cores.
.puc_cores <- function(n_cores = NULL) {
  if (!is.null(n_cores)) return(max(1L, as.integer(n_cores)))
  e <- Sys.getenv("PUC_CORES", "")
  if (nzchar(e) && !is.na(suppressWarnings(as.integer(e))))
    return(max(1L, as.integer(e)))
  max(1L, parallel::detectCores())
}

# Full sweep -> long data frame (one row per config x rep x lambda).
#
# Parallelism: the per-config rep loop is run with parallel::mclapply across
# `n_cores` (fork-based; Linux/macOS). Every rep is a pure function of its
# explicit seed (base_seed, ci, rp), so output is BYTE-IDENTICAL regardless of
# core count and of serial-vs-parallel. mclapply preserves input order, so the
# row order also matches the old serial code.
#
# Crash-safety / server runs: pass `checkpoint_csv` to enable per-config
# incremental append + resume. Each config's rows are flushed to disk the
# instant that config finishes, so a SIGTERM/kill loses at most the single
# in-progress config (not the whole run). On restart with the same path and
# resume=TRUE, already-complete configs are skipped.
#
# checkpoint_csv = NULL  -> original in-memory behaviour (used by unit tests).
puc_run <- function(n_rep = 100L, p = 300L, n_tr = 500L, n_te = 500L,
                    strict_n_rep = 20L, base_seed = 1000L,
                    checkpoint_csv = NULL, resume = TRUE,
                    n_cores = NULL) {
  cfgs <- puc_configs()
  lg   <- puc_lambda_grid()
  rows_per_config <- n_rep * length(lg)
  nc  <- .puc_cores(n_cores)

  done_configs <- integer(0)
  if (!is.null(checkpoint_csv) && resume && file.exists(checkpoint_csv)) {
    prev <- utils::read.csv(checkpoint_csv)
    # keep only configs that are FULLY complete; drop partial (killed mid-config)
    tab  <- table(prev$config)
    done_configs <- as.integer(names(tab)[tab >= rows_per_config])
    prev <- prev[prev$config %in% done_configs, , drop = FALSE]
    utils::write.csv(prev, checkpoint_csv, row.names = FALSE)  # clean rewrite
    message(sprintf("[puc] resume: %d config(s) already complete -> skipping: %s",
                     length(done_configs),
                     paste(done_configs, collapse = ",")))
  }

  message(sprintf("[puc] cores=%d  n_rep=%d  p=%d  strict_n_rep=%d",
                   nc, n_rep, p, strict_n_rep))
  rows <- list(); ri <- 0L
  for (ci in seq_len(nrow(cfgs))) {
    if (cfgs$config[ci] %in% done_configs) next
    h2 <- cfgs$h2[ci]; pc <- cfgs$p_causal[ci]

    # one rep -> data.frame of length(lg) rows; pure fn of its explicit seed
    eval_rep <- function(rp) {
      seed <- base_seed + ci * 100000L + rp
      bnd  <- puc_gen_train_test(h2, pc, p, n_tr, n_te, seed = seed)
      # individual-level 5CV elastic net — ONCE per rep (constant over lambda)
      iv  <- puc_indiv_5cv(bnd$X_tr, bnd$Y_tr, lg, seed = seed + 7L)
      r2_iv <- puc_r2_oos(iv$B, bnd$X_te, bnd$Y_te)
      f1_iv <- compute_f1(bnd$B_true, iv$B)
      do.call(rbind, lapply(seq_along(lg), function(li) {
        ev <- puc_eval_one(bnd, lg[[li]],
                            strict_n_rep = strict_n_rep,
                            strict_seed  = seed + li)
        data.frame(
          config = cfgs$config[ci], h2 = h2, p_causal = pc,
          rep = rp, lambda_idx = li,
          lambda_l1 = lg[[li]]$lambda_l1, lambda_l2 = lg[[li]]$lambda_l2,
          df = ev$df, f1 = ev$f1, r2_oos = ev$r2_oos,
          strict_score = ev$strict_score,
          strict_score_std = ev$strict_score_std,
          r2_indiv = r2_iv, f1_indiv = f1_iv)   # constant within (config,rep)
      }))
    }

    parts <- parallel::mclapply(seq_len(n_rep), eval_rep, mc.cores = nc)
    bad <- which(!vapply(parts, is.data.frame, logical(1)))
    if (length(bad)) {
      msg <- vapply(parts[bad], function(z) paste(as.character(z),
                    collapse = " "), character(1))
      stop(sprintf("[puc] config %d: %d rep(s) failed in parallel worker: %s",
                    cfgs$config[ci], length(bad),
                    paste(utils::head(msg, 3), collapse = " | ")))
    }
    cfg_df <- do.call(rbind, parts)              # mclapply preserves rep order
    if (!is.null(checkpoint_csv)) {                # flush this config NOW
      first <- !file.exists(checkpoint_csv)
      utils::write.table(cfg_df, checkpoint_csv, sep = ",",
                         row.names = FALSE, col.names = first,
                         append = !first)
    }
    ri <- ri + 1L; rows[[ri]] <- cfg_df
    message(sprintf("[puc] config %d/%d done (h2=%.2f p_causal=%.2f)%s",
                     ci, nrow(cfgs), h2, pc,
                     if (!is.null(checkpoint_csv)) " [flushed]" else ""))
  }

  if (!is.null(checkpoint_csv)) return(utils::read.csv(checkpoint_csv))
  do.call(rbind, rows)
}

# Per-(config,rep) summary: the 4 models' selected-model R2 and F1.
#   pumas_raw : lambda = argmax strict_score        (current PUMAS scoring)
#   pumas_std : lambda = argmax strict_score_std     (§5a weight-standardized)
#   oracle    : lambda = argmax r2_oos               (best coefficient combo)
#   indiv     : individual-level 5CV elastic net     (ideal reference)
puc_summarize <- function(df) {
  amax <- function(v) { v[!is.finite(v)] <- -Inf; which.max(v) }
  do.call(rbind, by(df, list(df$config, df$rep), function(g) {
    ir <- amax(g$strict_score)
    is <- amax(g$strict_score_std)
    io <- amax(g$r2_oos)
    data.frame(
      config = g$config[1], h2 = g$h2[1], p_causal = g$p_causal[1],
      rep = g$rep[1],
      r2_pumas_raw = g$r2_oos[ir], f1_pumas_raw = g$f1[ir],
      r2_pumas_std = g$r2_oos[is], f1_pumas_std = g$f1[is],
      r2_oracle    = g$r2_oos[io], f1_oracle    = g$f1[io],
      r2_indiv     = g$r2_indiv[1], f1_indiv    = g$f1_indiv[1])
  }))
}

puc_write_outputs <- function(df, summ, verdict,
                              csv_path = file.path(.PUC_ROOT, "benchmark",
                                "pumas_univariate_control.csv"),
                              md_path  = file.path(.PUC_ROOT, "benchmark",
                                "pumas_univariate_control_note.md")) {
  write.csv(df, csv_path, row.names = FALSE)
  fmt <- function(x) formatC(x, digits = 3, format = "f")
  lines <- c(
    "# PUMAS Univariate Control Pre-Experiment",
    "",
    sprintf("Single isoform (K=1), p=300, n_train=500, n_test=500, %d reps/config.",
            length(unique(df$rep))),
    "",
    "## Per-config rank correlation of univariate PUMAS-strict vs truth",
    "",
    "| config | h2 | p_causal | tau_f1 | tau_r2 | rho_f1 | rho_r2 |",
    "|---|---|---|---|---|---|---|")
  cfg_meta <- unique(df[, c("config","h2","p_causal")])
  for (i in seq_len(nrow(summ))) {
    cf <- summ$config[i]
    mh <- cfg_meta[cfg_meta$config == cf, ]
    lines <- c(lines, sprintf("| %d | %.2f | %.2f | %s | %s | %s | %s |",
      cf, mh$h2, mh$p_causal,
      fmt(summ$tau_f1[i]), fmt(summ$tau_r2[i]),
      fmt(summ$rho_f1[i]), fmt(summ$rho_r2[i])))
  }
  lines <- c(lines, "",
    sprintf("**Mean across configs:** tau_f1=%s tau_r2=%s rho_f1=%s rho_r2=%s",
      fmt(mean(summ$tau_f1, na.rm=TRUE)), fmt(mean(summ$tau_r2, na.rm=TRUE)),
      fmt(mean(summ$rho_f1, na.rm=TRUE)), fmt(mean(summ$rho_r2, na.rm=TRUE))),
    "",
    "Comparison baseline (multivariate strict, handoff §7): tau vs F1 ~ -0.44.",
    "", "## Verdict", "", verdict, "")
  writeLines(lines, md_path)
  invisible(list(csv = csv_path, md = md_path))
}

puc_main <- function() {
  t0 <- Sys.time()
  ckpt <- file.path(.PUC_ROOT, "benchmark",
                     "pumas_univariate_control_partial.csv")
  df   <- puc_run(checkpoint_csv = ckpt, resume = TRUE)  # crash-safe, resumable
  summ <- puc_corr_by_config(df)
  vrd  <- puc_verdict(summ)
  puc_write_outputs(df, summ, vrd)
  # 4-model per-(config,rep) summary CSV (requirement 4)
  msum <- puc_summarize(df)
  utils::write.csv(msum,
    file.path(.PUC_ROOT, "benchmark", "pumas_univariate_control_summary.csv"),
    row.names = FALSE)
  message(sprintf("[puc] summary written: %d (config,rep) rows", nrow(msum)))
  message(vrd)
  message(sprintf("[puc] done in %.1f min",
                  as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}

# ---- main-guard: experiment runs only when executed, not when sourced ----
if (sys.nframe() == 0L) {
  puc_main()
}
