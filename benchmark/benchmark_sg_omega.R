#!/usr/bin/env Rscript
# benchmark_sg_omega.R
#
# Compares SG (explicit + decoupled) × omega_method (shrink_invert vs identity)
# against MVSuSiE.  Reports F1, Frobenius, R², NonZero, and runtime.
#
# Usage: Rscript benchmark_sg_omega.R [--n-rep 10] [--cores 4]

.argv <- commandArgs(trailingOnly = TRUE)
.get  <- function(flag, default) {
  i <- which(.argv == flag)
  if (length(i) && length(.argv) > i) .argv[i + 1L] else default
}
.script_path <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) return(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = FALSE))
  normalizePath(".", mustWork = FALSE)
}
parse_num_list <- function(x, integer = FALSE) {
  vals <- trimws(strsplit(x, ",", fixed = TRUE)[[1]])
  vals <- vals[nzchar(vals)]
  if (!length(vals)) return(numeric(0))
  if (integer) as.integer(vals) else as.numeric(vals)
}
N_REP   <- as.integer(.get("--n-rep",  "10"))
N_CORES <- as.integer(.get("--cores",  as.character(min(4L, max(1L, parallel::detectCores() - 1L)))))
SIM_SOURCE <- .get("--sim-source", "ar")
MAYO_PATH <- .get("--mayo-path", "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt")
OUT_FILE <- .get("--out", "benchmark_sg_omega.csv")
N_SNPS <- as.integer(.get("--n-snps", "500"))
N_SAMPLES <- as.integer(.get("--n-samples", "500"))
N_TX <- as.integer(.get("--n-tx", "5"))
P_CAUSAL <- as.numeric(.get("--p-causal", "0.01"))
EQTL_H2 <- as.numeric(.get("--eqtl-h2", "0.05"))
EQTL_HET <- as.numeric(.get("--eqtl-nongenetic-corr", "0.0"))
RHO <- as.numeric(.get("--rho", "0.6"))
BLOCK_SIZE <- as.integer(.get("--block-size", "5"))
PS_VALS  <- parse_num_list(.get("--p-share-vals", "0,0.5,1"))
.script_dir <- dirname(.script_path())
.root <- if (dir.exists(file.path(.script_dir, "R"))) .script_dir else
  normalizePath(file.path(.script_dir, ".."), mustWork = FALSE)
OUT_PATH <- if (grepl("^/", OUT_FILE)) OUT_FILE else file.path(.script_dir, OUT_FILE)
cat(sprintf("SG omega benchmark  n_rep=%d  cores=%d  sim_source=%s\n\n",
            N_REP, N_CORES, SIM_SOURCE))

# ── Source smipR ────────────────────────────────────────────────────────────────
for (.f in c("utils.R", "simulation.R", "isotwas_simulation.R",
             "scoring.R", "optim.R", "models.R", "grid_search.R"))
  source(file.path(.root, "R", .f))

suppressPackageStartupMessages({
  library(parallel)
  if (requireNamespace("mvsusieR", quietly = TRUE)) library(mvsusieR)
})

# ── Evaluation helper ───────────────────────────────────────────────────────────
eval_B <- function(name, B, bundle, elapsed) {
  sc <- score_summary(B, bundle$R, bundle$C, bundle$S, n = bundle$n)
  data.frame(
    model     = name,
    f1        = compute_f1(bundle$B_true, B),
    frobenius = compute_frobenius(bundle$B_true, B),
    mean_r2   = sc$mean_r2,
    n_nonzero = sc$n_nonzero_snps,
    runtime_s = elapsed,
    stringsAsFactors = FALSE
  )
}

# ── Per-bundle evaluation ───────────────────────────────────────────────────────
eval_bundle <- function(bundle) {
  R <- bundle$R; C <- bundle$C; S <- bundle$S; n <- bundle$n
  p <- nrow(R); K <- ncol(C)
  rows <- list()

  safe_gs <- function(nm, fn, ...) {
    t0 <- proc.time()["elapsed"]
    B  <- tryCatch(fn(...)$B, error = function(e) matrix(0, p, K))
    eval_B(nm, B, bundle, proc.time()["elapsed"] - t0)
  }

  # 1. MVSuSiE (no varY)
  if (requireNamespace("mvsusieR", quietly = TRUE)) {
    t0 <- proc.time()["elapsed"]
    B  <- tryCatch({
      R_sym <- symmetrise(R); diag(R_sym) <- 1
      Z     <- C * sqrt(n)
      pv    <- diag(K) * 0.2
      res   <- mvsusieR::mvsusie_rss(Z = Z, R = R_sym, N = n,
                                      prior_variance = pv,
                                      L = 5, max_iter = 100, tol = 1e-3,
                                      verbosity = 0L)
      Bm <- .extract_mvsusie_coef(res, p, K)
      pip <- if (!is.null(res$pip)) as.numeric(res$pip) else rep(NA_real_, p)
      if (!anyNA(pip)) Bm[pip < 0.1, ] <- 0
      Bm
    }, error = function(e) matrix(0, p, K))
    rows[["MVSuSiE"]] <- eval_B("MVSuSiE", B, bundle, proc.time()["elapsed"] - t0)
  }

  # 2–3. SG_explicit: shrink_invert vs identity
  for (om in c("shrink_invert", "identity")) {
    nm <- paste0("SG_exp_", om)
    rows[[nm]] <- safe_gs(nm, ebic_grid_search_sg_explicit,
                          R, C, S, n,
                          lambda_g_vals = c(0.3, 0.2, 0.05, 0.01, 0.002),
                          lambda_s_vals = c(0),
                          lambda_r_vals = c(0.1, 0.01, 0.001),
                          gamma = 0.5,
                          omega_method = om,
                          verbose = FALSE)
  }

  # 4–5. SG_decoupled: shrink_invert vs identity
  # Tighter grid (drop lambda_refine=0.001 which caused 315s): 5×1×3×3 = 45 combos
  for (om in c("shrink_invert", "identity")) {
    nm <- paste0("SG_dec_", om)
    rows[[nm]] <- safe_gs(nm, ebic_grid_search_sg_decoupled,
                          R, C, S, n,
                          lambda_g_vals      = c(0.3, 0.2, 0.05, 0.01, 0.002),
                          lambda_s_vals      = c(0),
                          lambda_r           = 0.001,
                          lambda_refine_vals = c(0.2, 0.1, 0.01),
                          alpha_refine       = c(0, 0.5, 1.0),
                          gamma = 0.5,
                          omega_method = om,
                          verbose = FALSE)
  }

  do.call(rbind, rows)
}

# ── Jobs ────────────────────────────────────────────────────────────────────────
BASE_CFG <- list(K = N_TX, p = N_SNPS, n = N_SAMPLES, p_c = P_CAUSAL,
                 h2 = EQTL_H2, sigma_h = EQTL_HET, rho = RHO, block_size = BLOCK_SIZE)

jobs <- expand.grid(ps = PS_VALS, rep = seq_len(N_REP), stringsAsFactors = FALSE)

run_job <- function(i) {
  ps   <- jobs$ps[i]; rep <- jobs$rep[i]
  seed <- as.integer(round(ps * 100L)) * 1000L + rep - 1L
  cfg  <- do.call(sim_config, c(BASE_CFG, list(p_s = ps, seed = seed)))
  df   <- eval_bundle(generate_benchmark_bundle(cfg,
                                                sim_source = SIM_SOURCE,
                                                mayo_path = MAYO_PATH))
  df$p_share <- ps; df$rep <- rep; df
}

cat(sprintf("Running %d bundles on %d core(s)...\n", nrow(jobs), N_CORES))
t_start <- proc.time()["elapsed"]

raw_list <- if (N_CORES > 1L) {
  mclapply(seq_len(nrow(jobs)), run_job,
           mc.cores = N_CORES, mc.preschedule = FALSE)
} else {
  lapply(seq_len(nrow(jobs)), function(i) {
    if (i %% 3 == 0) cat(sprintf("  %d/%d\n", i, nrow(jobs)))
    run_job(i)
  })
}

wall <- proc.time()["elapsed"] - t_start
cat(sprintf("\nDone — %.1f s (%.1f min)\n\n", wall, wall / 60))

all_raw <- do.call(rbind, Filter(Negate(is.null), raw_list))

# ── Aggregate & print ──────────────────────────────────────────────────────────
MODEL_ORDER <- c("MVSuSiE",
                 "SG_exp_shrink_invert", "SG_exp_identity",
                 "SG_dec_shrink_invert", "SG_dec_identity")

cols_m <- c("f1", "frobenius", "mean_r2", "n_nonzero", "runtime_s")
agg <- aggregate(all_raw[, cols_m],
                 by = list(model = all_raw$model, p_share = all_raw$p_share),
                 FUN = function(x) mean(x, na.rm = TRUE))
agg_sd <- aggregate(all_raw[, c("f1", "runtime_s")],
                    by = list(model = all_raw$model, p_share = all_raw$p_share),
                    FUN = function(x) sd(x, na.rm = TRUE))
names(agg_sd)[-(1:2)] <- c("f1_sd", "rt_sd")
agg <- merge(agg, agg_sd, by = c("model", "p_share"))

for (ps in PS_VALS) {
  sub <- agg[agg$p_share == ps, ]
  ord <- MODEL_ORDER[MODEL_ORDER %in% sub$model]
  sub <- sub[match(ord, sub$model), ]
  cat(sprintf("──── p_share = %.1f ─────────────────────────────────────────────────\n", ps))
  cat(sprintf("%-24s %7s %7s %7s %8s %8s\n", "Model", "F1", "F1_sd", "Frob", "NonZero", "Time(s)"))
  cat(strrep("─", 72), "\n")
  for (i in seq_len(nrow(sub))) {
    r <- sub[i, ]
    cat(sprintf("%-24s %7.4f %7.4f %7.4f %8.1f %8.1f\n",
                r$model, r$f1, r$f1_sd, r$frobenius, r$n_nonzero, r$runtime_s))
  }
  cat("\n")
}

write.csv(all_raw, OUT_PATH, row.names = FALSE)
cat(sprintf("CSV → %s\n", OUT_PATH))
