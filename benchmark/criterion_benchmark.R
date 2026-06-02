# benchmark/criterion_benchmark.R — v2: multi-model comprehensive isoTWAS benchmark
#
# Usage (via shell):
#   bash run_benchmark.sh --geno-path PATH --positions-path PATH [--out-dir DIR]
#
# Usage (direct):
#   Rscript benchmark/criterion_benchmark.R \
#     --geno-path /path/to/07_final_snp_matrixeqtl_data.txt \
#     --positions-path /path/to/11_snp_positions_final_data.txt \
#     [--n-rep 5] [--cores 1] \
#     [--out-csv benchmark/criterion_calibration_v2.csv] \
#     [--sim-source isotwas|ar]   # ar = fast smoke/test mode (no real genotypes)
#
# Output CSV schema (one row per config × rep × model × criterion):
#   config, sim_rep, h2, p_causal, p_share, nongenetic_corr, n, p, K,
#   model, criterion, r2_oos, f1, frobenius, n_nonzero, runtime_s
#
# Parameter grid: FULL FACTORIAL over
#   h2    ∈ {0.05, 0.10, 0.25, 0.50}
#   p_c   ∈ {0.005, 0.01, 0.05, 0.10}
#   p_s   ∈ {0.0, 0.5, 1.0}
#   K     ∈ {2, 5, 10}                (# isoforms — now swept, no longer fixed)
#   ncorr ∈ {0.10, 0.25}              (eqtl_nongenetic_corr)
#   = 4×4×3×3×2 = 288 configs.   (p fixed at 500.)
#
# Models tested (each tunable model: EBIC pick + ORACLE = ideal/best-by-test-r2):
#   SG_decoupled × {ebic, oracle}  — ebic_grid_search_sg_decoupled()
#   UniEN        × {ebic}          — ebic_grid_search_univariate()
#   MVSuSiE      (fixed)           — fit_mvsusie()                     [needs mvsusieR]
#   SuSiE        (fixed)           — fit_susie()                       [needs susieR]
#   IndivEN      (5cv, reference)  — fit_indiv_glmnet() 5-fold CV (λ=lambda.min,
#                                    α per col by holdout R²)          [needs glmnet + X/Y]
#   "oracle" = among the model's parameter grid, the B with the best TRUE
#   out-of-sample R² on the held-out test set (model-capacity ceiling).
#   Dep-gated models (MVSuSiE, SuSiE, IndivEN) are skipped
#   without error when their package/data is absent.
#   (MRMASHR and MRCE dropped per user request — MRCE was prohibitively slow.)
#   (MVEnet removed — worst performer; MVSuSiE_SR removed per user request;
#    SG/SGdec PUMAS dropped in favour of the oracle ceiling.
#    SG_explicit removed 2026-05-31 — weaker than SG_decoupled across the board;
#    SuSiE_inf removed 2026-05-31 per user request.)
#
# EBIC is always gamma=0.5; "pumas" = pseudo_r2_hybrid (fast closed-form PUMAS).
# isoTWAS data: MOSTWAS::simGeno via simulate_isotwas_prediction_data().
# Seed SNPs extracted ONCE for all configs (same LD window across all reps).
# Checkpoint/resume: partial CSV written after every rep; re-run same command to continue.
#   Changing any param (n-rep, K, P, N_TR, N_TE, lambda grids) requires
#   deleting the partial CSV first — resume keys on (config, sim_rep) only.

# ── 0. Root detection & source ────────────────────────────────────────────────
`%||%` <- function(a, b) if (is.null(a)) b else a

.root <- local({
  fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  sp <- if (length(fa)) normalizePath(sub("^--file=","",fa[1]), mustWork=FALSE)
        else getwd()
  d  <- if (!isTRUE(file.info(sp)$isdir)) dirname(sp) else sp
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})
source(file.path(.root, "smipR.R"))

suppressPackageStartupMessages({
  if (requireNamespace("mvsusieR", quietly=TRUE)) library(mvsusieR)
  if (requireNamespace("glmnet",   quietly=TRUE)) library(glmnet)
})

# ── 1. CLI ────────────────────────────────────────────────────────────────────
.argv <- commandArgs(trailingOnly = TRUE)
.get  <- function(flag, default) {
  i <- which(.argv == flag)
  if (length(i) && length(.argv) > i) .argv[i + 1L] else default
}

GENO_PATH  <- .get("--geno-path",      "")
POS_PATH   <- .get("--positions-path", "")
SIM_SOURCE <- .get("--sim-source",     "isotwas")  # "ar" = no real genotypes needed
N_REP      <- as.integer(.get("--n-rep",  "5"))
N_CORES    <- as.integer(.get("--cores",  "1"))

# Pin BLAS to 1 thread per worker.  Forked children inherit OpenBLAS's cached
# thread-count from the parent, so Sys.setenv alone is not enough — we must call
# the C-level thread-setter directly.  RhpcBLASctl::blas_set_num_threads(1)
# calls openblas_set_num_threads(1), taking effect immediately in every process
# (parent + each forked child) regardless of cached state.
if (N_CORES > 1L) {
  if (!requireNamespace("RhpcBLASctl", quietly = TRUE))
    stop("Package 'RhpcBLASctl' is required for parallel mode. Install: install.packages('RhpcBLASctl')")
  Sys.setenv(OMP_NUM_THREADS       = "1")
  Sys.setenv(OPENBLAS_NUM_THREADS  = "1")
  Sys.setenv(MKL_NUM_THREADS       = "1")
  RhpcBLASctl::blas_set_num_threads(1)
  RhpcBLASctl::omp_set_num_threads(1)
  cat(sprintf("Parallel mode: %d cores (BLAS pinned to 1 thread per worker)\n",
              N_CORES))
}
OUT_CSV    <- .get("--out-csv",
               file.path(.root, "benchmark", "criterion_calibration_v2.csv"))

# ── 2. Constants ──────────────────────────────────────────────────────────────
GAMMA    <- 0.5    # EBIC γ — fixed at 0.5, not swept
P        <- 500L   # # SNPs — fixed
N_TR     <- as.integer(.get("--n-tr", "1500"))  # training samples per rep
N_TE     <- as.integer(.get("--n-te", "1000"))  # test samples per rep

LG_VALS  <- c(0.30, 0.15, 0.05, 0.01, 0.002)   # group-lasso λ grid
LR_VALS  <- c(0.10, 0.01, 0.001)                # ridge λ grid
LDC_VALS <- c(0.20, 0.10, 0.05, 0.01, 0.002)   # decoupled stage-1 λ grid

PARTIAL_CSV <- sub("\\.csv$", "_partial.csv", OUT_CSV)

HAS_MVSUSIE <- requireNamespace("mvsusieR", quietly=TRUE)
HAS_GLMNET  <- requireNamespace("glmnet",   quietly=TRUE)
HAS_SUSIER  <- requireNamespace("susieR",   quietly=TRUE)
# SuSiE-inf needs reticulate + the Python 'susieinf' module importable.
HAS_SUSIEINF <- requireNamespace("reticulate", quietly=TRUE) &&
                isTRUE(tryCatch(reticulate::py_module_available("susieinf"),
                                error = function(e) FALSE))

cat(sprintf(
  paste0("criterion_benchmark v2 | sim=%s | rep=%d | cores=%d\n",
         "  deps: mvsusieR=%s glmnet=%s susieR=%s susieinf=%s\n"),
  SIM_SOURCE, N_REP, N_CORES,
  HAS_MVSUSIE, HAS_GLMNET, HAS_SUSIER, HAS_SUSIEINF))

# ── 3. Full-factorial parameter configs ───────────────────────────────────────
H2_S    <- c(0.05, 0.10, 0.25, 0.50)
PC_S    <- c(0.005, 0.01, 0.05, 0.10)
PS_S    <- c(0.0, 0.5, 1.0)
K_S     <- c(2L, 5L, 10L)
NCORR_S <- c(0.10, 0.25)

build_configs <- function() {
  # Full Cartesian product; eqtl_h2 + ncorr never exceeds 1 (max 0.50+0.25).
  g <- expand.grid(h2 = H2_S, p_c = PC_S, p_s = PS_S, K = K_S, ncorr = NCORR_S,
                   KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  lapply(seq_len(nrow(g)), function(i) g[i, , drop = FALSE])
}
configs <- build_configs()
cat(sprintf("Full-factorial configs: %d  (h2×%d · pc×%d · ps×%d · K×%d · ncorr×%d)\n",
            length(configs), length(H2_S), length(PC_S), length(PS_S),
            length(K_S), length(NCORR_S)))

# ── 4. Seed SNPs: extracted once, reused across all configs ───────────────────
seed_snps <- if (SIM_SOURCE == "isotwas") {
  if (!nzchar(GENO_PATH) || !nzchar(POS_PATH))
    stop("--geno-path and --positions-path required when --sim-source=isotwas")
  cat("Extracting seed SNPs (awk stream, ~15s)...\n"); flush.console()
  sample_isotwas_seed_snps(P, seed=42L,
                           geno_path      = GENO_PATH,
                           positions_path = POS_PATH)
} else {
  NULL   # AR smoke mode: no genotype file needed
}

# Pre-compute simGeno Cholesky once: same seed_snps for ALL configs×reps,
# so L is constant. Savings per rep: 2×pbapply + crossprod(G) + chol(GRM).
L_simgeno <- if (SIM_SOURCE == "isotwas") {
  G <- as.matrix(seed_snps[, -1])
  G <- apply(G, 1, scale)
  GRM <- crossprod(G) / nrow(G)
  diag(GRM) <- diag(GRM) + 1
  chol(GRM)
} else NULL

# ── 5. Data generation ───────────────────────────────────────────────────────
make_splits <- function(cfg_df, seed) {
  if (SIM_SOURCE == "isotwas") {
    sim <- simulate_isotwas_prediction_data(
      seed_snps            = seed_snps,
      n_qtl                = N_TR + N_TE,
      p_causal             = cfg_df$p_c,
      prop_shared          = cfg_df$p_s,
      eqtl_h2              = cfg_df$h2,
      eqtl_nongenetic_corr = cfg_df$ncorr,
      n_tx                 = cfg_df$K,
      seed                 = seed,
      L_chol               = L_simgeno)
    split_isotwas_sim_data(sim, n_train = N_TR, seed = seed + 1L)
  } else {
    # AR smoke mode: pure base-R, no external packages (ncorr ignored here)
    Kc <- cfg_df$K
    cfg_ar <- sim_config(K=Kc, p=P, n=N_TR+N_TE,
                         p_c=cfg_df$p_c, p_s=cfg_df$p_s, h2=cfg_df$h2,
                         sigma_h=0, rho=0.6, block_size=5L, seed=seed)
    set.seed(seed)
    Xall  <- ar1_block_genotypes(N_TR+N_TE, P, 0.6, 5L)
    bun   <- generate_data(cfg_ar)
    se2   <- max(0, 1 - cfg_df$h2)
    Yall  <- scale(Xall) %*% bun$B_true +
             matrix(rnorm((N_TR+N_TE)*Kc, sd=sqrt(se2)), N_TR+N_TE, Kc)
    list(
      train  = list(X = Xall[seq_len(N_TR),  ], Y = Yall[seq_len(N_TR),  ]),
      test   = list(X = Xall[-seq_len(N_TR), ], Y = Yall[-seq_len(N_TR), ]),
      B_true = bun$B_true
    )
  }
}

# ── 6. Evaluation helpers ─────────────────────────────────────────────────────
eval_oos_r2 <- function(B, X_te, Y_te) {
  Xs <- scale(X_te); Ys <- scale(Y_te); Yhat <- Xs %*% B
  mean(sapply(seq_len(ncol(B)), function(k) {
    s <- sum(Ys[,k]^2)
    if (s < 1e-12) return(0)
    max(0, 1 - sum((Ys[,k] - Yhat[,k])^2) / s)
  }))
}

eval_row <- function(model, criterion, B, B_true, X_te, Y_te, t0) {
  data.frame(
    model     = model,
    criterion = criterion,
    r2_oos    = eval_oos_r2(B, X_te, Y_te),
    f1        = compute_f1(B_true, B),
    frobenius = compute_frobenius(B_true, B),
    n_nonzero = sum(apply(abs(B) > 1e-8, 1, any)),
    runtime_s = as.numeric(proc.time()["elapsed"] - t0),
    stringsAsFactors = FALSE
  )
}

safe_B <- function(expr, p, k)
  tryCatch(expr, error = function(e) { message("WARN: ", e$message); matrix(0, p, k) })

# Like safe_B but also maps a NULL/empty result (e.g. a grid that returned NULL)
# to a zero matrix — bare safe_B only converts on *error*, and a NULL B crashes
# eval_oos_r2/compute_f1.
safe_B2 <- function(B, p, k) safe_B(if (is.null(B)) matrix(0, p, k) else B, p, k)

# Oracle / ideal pick: among a model's candidate B's (its full parameter grid),
# return the one with the best TRUE out-of-sample R² on the held-out test set.
# This is the model-capacity ceiling — what the model would achieve if the
# tuning parameter were chosen optimally instead of by a criterion. The
# criterion-selected B is always included so oracle ≥ criterion by construction.
pick_oracle <- function(cands, X_te, Y_te, p, k) {
  cands <- Filter(function(B) is.matrix(B) && nrow(B) == p && ncol(B) == k, cands)
  if (!length(cands)) return(matrix(0, p, k))
  r2 <- vapply(cands, function(B)
    tryCatch(eval_oos_r2(B, X_te, Y_te), error = function(e) -Inf), numeric(1))
  cands[[which.max(r2)]]
}

# ── 7. Per-rep: fit all model×criterion combos, evaluate on test set ──────────
run_rep <- function(cfg_df, seed) {
  cfg_label <- sprintf("[h2=%.2f pc=%.3f ps=%.1f K=%d nc=%.2f seed=%d]",
                       cfg_df$h2, cfg_df$p_c, cfg_df$p_s, cfg_df$K, cfg_df$ncorr, seed)

  message(sprintf("%s data gen start", cfg_label))
  sp     <- make_splits(cfg_df, seed)
  X_tr   <- sp$train$X;  Y_tr <- sp$train$Y
  X_te   <- sp$test$X;   Y_te <- sp$test$Y
  B_true <- sp$B_true
  p      <- nrow(B_true)
  k      <- ncol(B_true)

  ss <- compute_sufficient_stats(scale(X_tr), scale(Y_tr))
  R  <- ss$R; diag(R) <- 1
  C  <- ss$C
  S  <- ss$S
  n  <- N_TR
  message(sprintf("%s data gen done (X=%dx%d)", cfg_label, nrow(X_tr), ncol(X_tr)))

  rows <- list()

  # ── SG_explicit REMOVED (per user request, 2026-05-31) ────────────────────
  # Both SG_explicit.ebic and SG_explicit.oracle dropped: SG_explicit.ebic was
  # comprehensively weaker than SG_decoupled.ebic (r2_oos better in 99.7% of
  # configs). ebic_grid_search_sg_explicit() remains in the codebase, just not
  # benchmarked.

  # ── MVEnet REMOVED ────────────────────────────────────────────────────────
  # MVEnet (both EBIC and PUMAS) was consistently the worst performer and has
  # been dropped from the comparison.

  # ── Tunable: SG_decoupled × {ebic, oracle} ───────────────────────────────
  # EBIC pick ($B) + oracle over the stage-1 candidate grid ($B_per_combo).
  message(sprintf("%s SG_decoupled start", cfg_label))
  t0 <- proc.time()["elapsed"]
  sgd <- tryCatch(
    ebic_grid_search_sg_decoupled(R, C, S, n,
      lambda_g_vals=LDC_VALS, lambda_s_vals=0,
      lambda_r=0.001, gamma=GAMMA, criterion="ebic",
      return_candidates=TRUE),
    error = function(e) NULL)
  B_ebic <- safe_B2(sgd$B, p, k)
  rows[["sgd_ebic"]]   <- eval_row("SG_decoupled", "ebic", B_ebic, B_true, X_te, Y_te, t0)
  # Oracle over the FULL joint (stage-1 × stage-2) grid; B_per_combo (assembled)
  # and the EBIC B are included too so oracle ≥ ebic.
  B_orac <- pick_oracle(c(sgd$B_joint_candidates, sgd$B_per_combo, list(sgd$B)),
                        X_te, Y_te, p, k)
  rows[["sgd_oracle"]] <- eval_row("SG_decoupled", "oracle", B_orac, B_true, X_te, Y_te, t0)
  message(sprintf("%s SG_decoupled done (%.1fs)", cfg_label,
                  as.numeric(proc.time()["elapsed"] - t0)))

  # ── MRCE REMOVED (per user request — far too slow: ~100s/rep) ─────────────
  # Alternating sparse-group FISTA + graphical lasso over a 140-point grid was
  # the dominant runtime cost. ebic_grid_search_mrce() (with return_candidates)
  # remains in the codebase, just not benchmarked.

  # ── Tunable: UniEN × ebic ────────────────────────────────────────────────
  message(sprintf("%s UniEN+ebic start", cfg_label))
  t0 <- proc.time()["elapsed"]
  B  <- safe_B(
    ebic_grid_search_univariate(R, C, S, n, nlambda=40, gamma=GAMMA)$B, p, k)
  rows[["uni_ebic"]] <- eval_row("UniEN", "ebic", B, B_true, X_te, Y_te, t0)
  message(sprintf("%s UniEN+ebic done (%.1fs)", cfg_label,
                  as.numeric(proc.time()["elapsed"] - t0)))

  # ── Fixed: MVSuSiE ────────────────────────────────────────────────────────
  if (HAS_MVSUSIE) {
    message(sprintf("%s MVSuSiE start", cfg_label))
    t0 <- proc.time()["elapsed"]
    B  <- safe_B(fit_mvsusie(R, C, S, n, L=10L)$B, p, k)
    rows[["mvsusie"]] <- eval_row("MVSuSiE", "fixed", B, B_true, X_te, Y_te, t0)
    message(sprintf("%s MVSuSiE done (%.1fs)", cfg_label,
                    as.numeric(proc.time()["elapsed"] - t0)))
  }

  # ── Fixed: SuSiE (univariate Bayesian, susieR::susie_rss per isoform) ─────
  if (HAS_SUSIER) {
    message(sprintf("%s SuSiE start", cfg_label))
    t0 <- proc.time()["elapsed"]
    B  <- safe_B(fit_susie(R, C, S, n, L=10L)$B, p, k)
    rows[["susie"]] <- eval_row("SuSiE", "fixed", B, B_true, X_te, Y_te, t0)
    message(sprintf("%s SuSiE done (%.1fs)", cfg_label,
                    as.numeric(proc.time()["elapsed"] - t0)))
  }

  # ── SuSiE-inf REMOVED (per user request, 2026-05-31) ──────────────────────
  # fit_susie_inf() (Python susieinf via reticulate) remains in the codebase,
  # just not benchmarked.

  # ── MVSuSiE_SR REMOVED (per user request) ─────────────────────────────────
  # The two-stage select→ridge model is no longer benchmarked.
  # ebic_grid_search_mvsusie_ridge() remains in the codebase, just not called here.

  # ── Fixed: IndivEN (individual-level reference) ───────────────────────────
  if (HAS_GLMNET) {
    message(sprintf("%s IndivEN start", cfg_label))
    t0 <- proc.time()["elapsed"]
    B  <- safe_B(fit_indiv_glmnet(X_tr, Y_tr)$B, p, k)
    rows[["indiv"]] <- eval_row("IndivEN", "5cv", B, B_true, X_te, Y_te, t0)
    message(sprintf("%s IndivEN done (%.1fs)", cfg_label,
                    as.numeric(proc.time()["elapsed"] - t0)))
  }

  do.call(rbind, rows)
}

# ── 8. Checkpoint / resume ────────────────────────────────────────────────────
done_keys <- character(0)
all_rows  <- list()
if (file.exists(PARTIAL_CSV)) {
  prev      <- read.csv(PARTIAL_CSV, stringsAsFactors=FALSE)
  done_keys <- unique(paste(prev$config, prev$sim_rep, sep="_"))
  all_rows  <- list(prev)
  cat(sprintf("Resuming: %d prior rows (%d config×rep combos) loaded.\n",
              nrow(prev), length(done_keys)))
}

# ── 9. Main loop ──────────────────────────────────────────────────────────────
t_start <- proc.time()["elapsed"]

.run_one_rep <- function(rep, ci, cfg_df) {
  # Re-pin BLAS in forked child: OpenBLAS may have cached multi-threaded state
  # from the parent that survives fork().  blas_set_num_threads(1) forces the
  # override regardless of cached settings.
  if (N_CORES > 1L) {
    RhpcBLASctl::blas_set_num_threads(1)
    RhpcBLASctl::omp_set_num_threads(1)
  }
  key <- paste(ci, rep, sep = "_")
  seed <- 1000L * ci + rep
  result <- tryCatch({
    rep_df <- run_rep(cfg_df, seed)
    meta   <- data.frame(
      config          = ci,        sim_rep  = rep,
      h2              = cfg_df$h2,  p_causal = cfg_df$p_c,
      p_share         = cfg_df$p_s, nongenetic_corr = cfg_df$ncorr,
      n               = N_TR,       p        = P,        K = cfg_df$K,
      stringsAsFactors = FALSE)
    cbind(meta, rep_df, row.names = NULL)
  }, error = function(e) {
    message(sprintf("\nERROR config=%d rep=%d: %s", ci, rep, e$message))
    NULL
  })
  result
}

ci <- 0L
for (cfg_df in configs) {
  ci <- ci + 1L
  cfg_label <- sprintf("cfg %d/%d [h2=%.2f pc=%.3f ps=%.1f K=%d nc=%.2f]",
                       ci, length(configs),
                       cfg_df$h2, cfg_df$p_c, cfg_df$p_s, cfg_df$K, cfg_df$ncorr)

  # Determine which reps still need running for this config
  rep_seq <- seq_len(N_REP)
  pending <- rep_seq[!paste(ci, rep_seq, sep = "_") %in% done_keys]
  n_done  <- N_REP - length(pending)
  if (length(pending) == 0L) {
    cat(sprintf("  %s — all %d reps done, skipping\n", cfg_label, n_done))
    next
  }

  if (N_CORES > 1L) {
    cat(sprintf("  %s — %d pending reps (%d done) on %d cores ...\n",
                cfg_label, length(pending), n_done, N_CORES))
    flush.console()

    results <- parallel::mclapply(pending, .run_one_rep,
                                  ci = ci, cfg_df = cfg_df,
                                  mc.cores = N_CORES)
    n_ok <- sum(!vapply(results, is.null, logical(1L)))
    if (n_ok > 0L) all_rows <- c(all_rows, results[!vapply(results, is.null, logical(1L))])
    cat(sprintf("    %d/%d reps OK\n", n_ok, length(pending)))
  } else {
    # Serial path: per-rep progress + per-rep checkpoint (original behaviour)
    for (rep in pending) {
      cat(sprintf("  %s rep %d/%d  ...", cfg_label, rep, N_REP))
      flush.console()
      result <- .run_one_rep(rep, ci, cfg_df)
      if (!is.null(result)) {
        all_rows <- c(all_rows, list(result))
        cat(sprintf(" %d models\n", nrow(result)))
      } else {
        cat(" FAILED\n")
      }
      if (length(all_rows)) {
        write.csv(do.call(rbind, all_rows), PARTIAL_CSV, row.names = FALSE)
      }
    }
  }

  # Write checkpoint after each config
  if (length(all_rows)) {
    write.csv(do.call(rbind, all_rows), PARTIAL_CSV, row.names = FALSE)
  }
  cat(sprintf("  [%s done — %.0fs elapsed]\n",
              cfg_label,
              as.numeric(proc.time()["elapsed"] - t_start)))
}

DF <- do.call(rbind, all_rows)
write.csv(DF, OUT_CSV, row.names=FALSE)
cat(sprintf("\nWrote %d rows → %s\n  (%.0f s total)\n",
            nrow(DF), OUT_CSV,
            as.numeric(proc.time()["elapsed"] - t_start)))
