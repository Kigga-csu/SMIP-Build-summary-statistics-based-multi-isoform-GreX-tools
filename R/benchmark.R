# benchmark.R — BenchmarkRunner equivalent
#
# run_benchmark()   : fits one or more models on a DataBundle, returns a data.frame
# run_benchmark_reps(): repeats over a list of DataBundles, averages metrics
# summarise_results() : formats a wide metrics table for printing

# ── Internal: fit one model on one DataBundle ─────────────────────────────────

.fit_one <- function(model_name, model_spec, bundle, verbose) {
  fn     <- model_spec$fn
  params <- model_spec$params

  t0 <- proc.time()["elapsed"]
  res <- tryCatch(
    do.call(fn, c(list(R = bundle$R, C = bundle$C, S = bundle$S, n = bundle$n),
                  params)),
    error = function(e) {
      if (verbose) cat(sprintf("  [WARN] %s failed: %s\n", model_name, e$message))
      list(B = matrix(0, nrow(bundle$C), ncol(bundle$C)))
    }
  )
  elapsed <- proc.time()["elapsed"] - t0

  B <- res$B
  sc <- score_summary(B, bundle$R, bundle$C, bundle$S, n = bundle$n)
  f1 <- compute_f1(bundle$B_true, B)
  fr <- compute_frobenius(bundle$B_true, B)

  data.frame(
    model        = model_name,
    mean_r2      = sc$mean_r2,
    mean_r2_adj  = if (!is.null(sc$mean_r2_adj)) sc$mean_r2_adj else NA_real_,
    f1           = f1,
    frobenius    = fr,
    n_nonzero    = sc$n_nonzero_snps,
    runtime_s    = elapsed,
    stringsAsFactors = FALSE
  )
}

# ── run_benchmark: one DataBundle, possibly multiple reps ─────────────────────
#
# models_list: named list; each element is list(fn = <function>, params = <list>)
# bundle     : DataBundle from generate_data()
# verbose    : print per-model progress

run_benchmark <- function(models_list, bundle, verbose = TRUE) {
  rows <- vector("list", length(models_list))
  for (i in seq_along(models_list)) {
    nm <- names(models_list)[i]
    if (verbose) cat(sprintf("  Fitting %-20s ...", nm))
    row <- .fit_one(nm, models_list[[i]], bundle, verbose = FALSE)
    if (verbose)
      cat(sprintf(" R2=%.3f  F1=%.3f  Frob=%.3f  t=%.1fs\n",
                  row$mean_r2, row$f1, row$frobenius, row$runtime_s))
    rows[[i]] <- row
  }
  do.call(rbind, rows)
}

# ── run_benchmark_reps: multiple DataBundles, average across reps ─────────────
#
# bundles: list of DataBundle objects

run_benchmark_reps <- function(models_list, bundles, verbose = TRUE) {
  all_rows <- vector("list", length(bundles))
  for (r in seq_along(bundles)) {
    if (verbose) cat(sprintf("\n── Rep %d/%d ─────────────────────────────────\n",
                              r, length(bundles)))
    all_rows[[r]] <- run_benchmark(models_list, bundles[[r]], verbose = verbose)
  }
  full <- do.call(rbind, all_rows)

  # Average across reps
  agg <- aggregate(
    cbind(mean_r2, mean_r2_adj, f1, frobenius, n_nonzero, runtime_s) ~ model,
    data = full,
    FUN  = mean,
    na.action = na.pass
  )
  agg
}

# ── summarise_results: formatted table ────────────────────────────────────────

summarise_results <- function(df, title = "Benchmark Results") {
  has_adj     <- "mean_r2_adj" %in% names(df)
  has_nonzero <- "n_nonzero"   %in% names(df)
  hr(title)
  cat(sprintf("%-22s %8s %10s %8s %10s %8s %8s\n",
              "Model", "R2",
              if (has_adj) "R2_adj" else "      ",
              "F1", "Frobenius",
              if (has_nonzero) "NonZero" else "       ",
              "Time(s)"))
  hr()
  df <- df[order(-df$mean_r2), ]
  for (i in seq_len(nrow(df))) {
    r       <- df[i, ]
    r2_adj  <- if (has_adj && !is.null(r$mean_r2_adj) && length(r$mean_r2_adj) > 0 &&
                   !is.na(r$mean_r2_adj)) r$mean_r2_adj else NA_real_
    nonzero <- if (has_nonzero && !is.null(r$n_nonzero) && length(r$n_nonzero) > 0 &&
                   !is.na(r$n_nonzero)) r$n_nonzero else NA_real_
    cat(sprintf("%-22s %8.4f %10s %8.4f %10.4f %8s %8.1f\n",
                r$model,
                r$mean_r2,
                if (!is.na(r2_adj))  sprintf("%.4f", r2_adj)  else "    -   ",
                r$f1,
                r$frobenius,
                if (!is.na(nonzero)) sprintf("%7.0f", nonzero) else "      - ",
                r$runtime_s))
  }
  hr()
  invisible(df)
}

# ── run_benchmark_configs: scenario_D style ───────────────────────────────────
#
# configs   : list of SimConfig from scenario_D_configs()
# models_list: as above
# n_rep     : replications per config
# use_tuning: if TRUE, replace fixed-lambda models with EBIC-tuned versions

run_benchmark_configs <- function(configs, models_list, n_rep = 2,
                                   verbose = TRUE, use_tuning = FALSE) {
  all_results <- list()

  for (ci in seq_along(configs)) {
    cfg <- configs[[ci]]
    if (verbose) {
      cat(sprintf("\n══ Config %d/%d  n=%d p_s=%.1f pc=%.2f h2=%.2f sh=%.2f ══\n",
                  ci, length(configs),
                  cfg$n, cfg$p_s, cfg$p_c, cfg$h2, cfg$sigma_h))
    }

    bundles <- lapply(seq_len(n_rep), function(r) {
      cfg$seed <- (ci - 1L) * 100L + r - 1L
      generate_data(cfg)
    })

    res <- run_benchmark_reps(models_list, bundles, verbose = verbose)
    res$config_id <- ci
    res$n         <- cfg$n
    res$p_s       <- cfg$p_s
    res$p_c       <- cfg$p_c
    res$h2        <- cfg$h2
    res$sigma_h   <- cfg$sigma_h

    all_results[[ci]] <- res
  }

  do.call(rbind, all_results)
}
