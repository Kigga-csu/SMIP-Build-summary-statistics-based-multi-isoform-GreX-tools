#!/usr/bin/env Rscript
# benchmark_mvsusie_covar.R
#
# Focused comparison: MVSuSiE without S vs MVSuSiE with varY=S.
# All other models excluded.
#
# Usage: Rscript benchmark_mvsusie_covar.R [--n-rep 20] [--cores 4]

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
N_REP   <- as.integer(.get("--n-rep",  "20"))
N_CORES <- as.integer(.get("--cores",  as.character(min(4L, max(1L, parallel::detectCores() - 1L)))))
SIM_SOURCE <- .get("--sim-source", "ar")
MAYO_PATH <- .get("--mayo-path", "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt")
OUT_FILE <- .get("--out", "benchmark_mvsusie_covar.csv")
N_SNPS <- as.integer(.get("--n-snps", "500"))
N_SAMPLES <- as.integer(.get("--n-samples", "500"))
N_TX <- as.integer(.get("--n-tx", "5"))
P_CAUSAL <- as.numeric(.get("--p-causal", "0.01"))
EQTL_H2 <- as.numeric(.get("--eqtl-h2", "0.05"))
RHO <- as.numeric(.get("--rho", "0.6"))
BLOCK_SIZE <- as.integer(.get("--block-size", "5"))
PS_VALS  <- parse_num_list(.get("--p-share-vals", "0,0.5,1"))
SH_VALS  <- parse_num_list(.get("--sigma-h-vals", "0.1,0.2"))
.script_dir <- dirname(.script_path())
.root <- if (dir.exists(file.path(.script_dir, "R"))) .script_dir else
  normalizePath(file.path(.script_dir, ".."), mustWork = FALSE)
OUT_PATH <- if (grepl("^/", OUT_FILE)) OUT_FILE else file.path(.script_dir, OUT_FILE)
cat(sprintf("MVSuSiE covariance study  n_rep=%d  cores=%d  sim_source=%s\n\n",
            N_REP, N_CORES, SIM_SOURCE))

# ── Source smipR ────────────────────────────────────────────────────────────────
for (.f in c("utils.R", "simulation.R", "isotwas_simulation.R",
             "scoring.R", "optim.R", "models.R"))
  source(file.path(.root, "R", .f))

suppressPackageStartupMessages({
  library(parallel)
  if (requireNamespace("mvsusieR", quietly = TRUE)) library(mvsusieR)
})
if (!requireNamespace("mvsusieR", quietly = TRUE))
  stop("mvsusieR is required")

# ── Two model wrappers ──────────────────────────────────────────────────────────

.run_mvsusie <- function(R, C, S, n, K, use_S, pip_threshold = 0.1) {
  R_sym <- symmetrise(R); diag(R_sym) <- 1
  Z     <- C * sqrt(n)
  pv    <- diag(K) * 0.2
  args  <- list(Z = Z, R = R_sym, N = n, prior_variance = pv,
                L = 5, max_iter = 100, tol = 1e-3, verbosity = 0L)
  if (use_S) args$varY <- S
  res <- tryCatch(do.call(mvsusieR::mvsusie_rss, args), error = function(e) NULL)
  if (is.null(res)) return(matrix(0, nrow(C), K))
  B   <- .extract_mvsusie_coef(res, nrow(C), K)
  pip <- if (!is.null(res$pip)) as.numeric(res$pip) else rep(NA_real_, nrow(C))
  if (!anyNA(pip) && pip_threshold > 0) B[pip < pip_threshold, ] <- 0
  B
}

fit_mvsusie_noS <- function(R, C, S, n, K, ...) .run_mvsusie(R, C, S, n, K, use_S = FALSE)
fit_mvsusie_S   <- function(R, C, S, n, K, ...) .run_mvsusie(R, C, S, n, K, use_S = TRUE)

# ── Evaluation ─────────────────────────────────────────────────────────────────

eval_B <- function(name, B, bundle, elapsed) {
  sc <- score_summary(B, bundle$R, bundle$C, bundle$S, n = bundle$n)
  data.frame(
    model      = name,
    f1         = compute_f1(bundle$B_true, B),
    frobenius  = compute_frobenius(bundle$B_true, B),
    mean_r2    = sc$mean_r2,
    n_nonzero  = sc$n_nonzero_snps,
    runtime_s  = elapsed,
    stringsAsFactors = FALSE
  )
}

eval_bundle <- function(bundle) {
  p <- nrow(bundle$R); K <- ncol(bundle$C); n <- bundle$n
  rows <- list()
  for (nm in c("MVSuSiE_noS", "MVSuSiE_S")) {
    fn <- if (nm == "MVSuSiE_noS") fit_mvsusie_noS else fit_mvsusie_S
    t0 <- proc.time()["elapsed"]
    B  <- fn(bundle$R, bundle$C, bundle$S, n, K)
    rows[[nm]] <- eval_B(nm, B, bundle, proc.time()["elapsed"] - t0)
  }
  do.call(rbind, rows)
}

# ── Jobs ────────────────────────────────────────────────────────────────────────
BASE_CFG <- list(K = N_TX, p = N_SNPS, n = N_SAMPLES, p_c = P_CAUSAL,
                 h2 = EQTL_H2, rho = RHO, block_size = BLOCK_SIZE)

jobs <- expand.grid(ps = PS_VALS, sh = SH_VALS, rep = seq_len(N_REP),
                    stringsAsFactors = FALSE)

run_job <- function(i) {
  ps <- jobs$ps[i]; sh <- jobs$sh[i]; rep <- jobs$rep[i]
  seed <- as.integer(round(ps * 100L + sh * 10L)) * 1000L + rep - 1L
  cfg  <- do.call(sim_config, c(BASE_CFG, list(p_s = ps, sigma_h = sh, seed = seed)))
  df   <- eval_bundle(generate_benchmark_bundle(cfg,
                                                sim_source = SIM_SOURCE,
                                                mayo_path = MAYO_PATH))
  df$p_share <- ps; df$sigma_h <- sh; df$rep <- rep; df
}

cat(sprintf("Running %d bundles on %d core(s)...\n", nrow(jobs), N_CORES))
t_start <- proc.time()["elapsed"]

raw_list <- if (N_CORES > 1L) {
  mclapply(seq_len(nrow(jobs)), run_job,
           mc.cores = N_CORES, mc.preschedule = FALSE)
} else {
  lapply(seq_len(nrow(jobs)), function(i) {
    if (i %% 5 == 0) cat(sprintf("  %d/%d\n", i, nrow(jobs)))
    run_job(i)
  })
}

wall <- proc.time()["elapsed"] - t_start
cat(sprintf("\nDone — %.1f s (%.1f min)\n\n", wall, wall / 60))

all_raw <- do.call(rbind, Filter(Negate(is.null), raw_list))

# ── Aggregate & print ──────────────────────────────────────────────────────────
cols_m <- c("f1", "frobenius", "mean_r2", "n_nonzero", "runtime_s")

agg <- aggregate(all_raw[, cols_m],
                 by = list(model = all_raw$model, p_share = all_raw$p_share,
                           sigma_h = all_raw$sigma_h),
                 FUN = function(x) mean(x, na.rm = TRUE))
agg_sd <- aggregate(all_raw[, c("f1", "frobenius")],
                    by = list(model = all_raw$model, p_share = all_raw$p_share,
                              sigma_h = all_raw$sigma_h),
                    FUN = function(x) sd(x, na.rm = TRUE))
names(agg_sd)[-(1:3)] <- c("f1_sd", "frobenius_sd")
agg <- merge(agg, agg_sd, by = c("model", "p_share", "sigma_h"))

MODEL_ORDER <- c("MVSuSiE_noS", "MVSuSiE_S")

for (sh in SH_VALS) {
  cat(sprintf("\n════ sigma_h = %.1f ════════════════════════════════════════════\n", sh))
  for (ps in PS_VALS) {
    sub <- agg[agg$p_share == ps & agg$sigma_h == sh, ]
    sub <- sub[match(MODEL_ORDER[MODEL_ORDER %in% sub$model], sub$model), ]
    cat(sprintf("  ── p_share = %.1f\n", ps))
    cat(sprintf("  %-16s %8s %8s %8s %8s %8s\n",
                "Model", "F1", "F1_sd", "Frob", "R2", "NonZero"))
    cat("  ", strrep("─", 60), "\n", sep = "")
    for (i in seq_len(nrow(sub))) {
      r <- sub[i, ]
      cat(sprintf("  %-16s %8.4f %8.4f %8.4f %8.4f %8.1f\n",
                  r$model, r$f1, r$f1_sd, r$frobenius, r$mean_r2, r$n_nonzero))
    }
    cat("\n")
  }
}

# ── Save CSV ───────────────────────────────────────────────────────────────────
write.csv(all_raw, OUT_PATH, row.names = FALSE)
cat(sprintf("CSV → %s\n", OUT_PATH))
