# isotwas_simulation.R -- port of isoTWAS `prediction.sim` data generation
#
# This file isolates the upstream simulation pipeline used in:
#   /Users/wangshixian/Documents/project/SMIP/isotwas_manu_scripts/Simulations/SimulatePredictions_New.R
# so we can reuse it directly for train/test benchmarking in smip_codex.

load_mayo_seed_snps <- function(
    path = "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt",
    n_snps = NULL,
    drop_zero_var = TRUE
) {
  if (!requireNamespace("data.table", quietly = TRUE))
    stop("Package 'data.table' is required for load_mayo_seed_snps()")

  raw <- data.table::fread(path,
                           data.table = FALSE,
                           sep = "\t",
                           nrows = n_snps)
  if (ncol(raw) < 2L)
    stop("Expected a SNP table with one SNP-id column plus sample columns.")

  snp_ids <- raw[[1]]
  geno <- as.matrix(raw[, -1, drop = FALSE])
  storage.mode(geno) <- "numeric"

  for (i in seq_len(nrow(geno))) {
    miss <- is.na(geno[i, ])
    if (any(miss)) {
      mu <- mean(geno[i, ], na.rm = TRUE)
      if (!is.finite(mu)) mu <- 0
      geno[i, miss] <- mu
    }
  }

  keep <- rep(TRUE, nrow(geno))
  if (drop_zero_var) {
    keep <- apply(geno, 1, stats::var) > 0
  }

  out <- data.frame(SNP = snp_ids[keep],
                    geno[keep, , drop = FALSE],
                    check.names = FALSE,
                    row.names = NULL)
  out
}

# ── Random contiguous-window seed-SNP sampler ─────────────────────────────────
#
# Picks a RANDOM contiguous window of `p` SNPs on a RANDOM single chromosome,
# using the position file (snpid chr pos), intersected with the genotype file
# by snpid. Genotypes for only those `p` SNPs are stream-extracted from the big
# matrix via awk (one pass, low memory — the full matrix is NEVER loaded).
#
# Call this ONCE per benchmark run; pass the returned seed_snps to every
# generate_benchmark_bundle(... seed_snps = ) call (reuse for all param combos).
# Output format == load_mayo_seed_snps(): data.frame(SNP, <sample cols ...>).
sample_isotwas_seed_snps <- function(
    p,
    seed           = NULL,
    geno_path      = "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt",
    positions_path = "/Users/wangshixian/Documents/project/SMIP/data/mayo/11_snp_positions_final_data.txt",
    drop_zero_var  = TRUE,
    autosomes_only = TRUE,         # TWAS standard: chr 1..22 only
    regularize_ld  = TRUE,         # fix near-zero-var SNPs before passing to simGeno
    verbose        = TRUE
) {
  if (!requireNamespace("data.table", quietly = TRUE))
    stop("Package 'data.table' is required for sample_isotwas_seed_snps()")
  for (f in c(geno_path, positions_path))
    if (!file.exists(f)) stop("Missing data file: ", f)
  if (!is.null(seed)) set.seed(seed)

  # 1. position map (small: snpid chr pos), and genotype snpid list (col 1 only)
  pos <- data.table::fread(positions_path, data.table = FALSE,
                           sep = "\t", header = TRUE)
  names(pos)[1:3] <- c("snpid", "chr", "pos")
  geno_ids <- data.table::fread(geno_path, data.table = FALSE,
                                sep = "\t", header = TRUE, select = 1L)[[1]]

  # 2. intersect, optionally restrict to autosomes, sort by (chr, pos)
  pos <- pos[pos$snpid %in% geno_ids, , drop = FALSE]
  if (autosomes_only)
    pos <- pos[suppressWarnings(as.integer(pos$chr)) %in% 1:22, , drop = FALSE]
  pos <- pos[order(as.integer(pos$chr), pos$pos), , drop = FALSE]
  if (nrow(pos) < p)
    stop("Not enough overlapping SNPs (", nrow(pos), ") for p=", p)

  # 3. random chromosome that has >= a buffered window, then random start
  buf  <- p + ceiling(0.10 * p) + 20L          # over-select; trimmed after QC
  cnt  <- table(pos$chr)
  ok_chr <- names(cnt)[cnt >= buf]
  if (!length(ok_chr))                          # fall back: largest chr
    ok_chr <- names(cnt)[which.max(cnt)]
  chr_sel <- ok_chr[sample.int(length(ok_chr), 1L)]
  sub <- pos[pos$chr == chr_sel, , drop = FALSE] # already pos-sorted
  win <- min(buf, nrow(sub))
  start <- sample.int(nrow(sub) - win + 1L, 1L)
  cand  <- sub$snpid[start:(start + win - 1L)]   # contiguous by pos

  # 4. stream-extract ONLY these rows from the big matrix (awk, one pass)
  idf <- tempfile(fileext = ".txt"); on.exit(unlink(idf), add = TRUE)
  writeLines(cand, idf)
  cmd <- sprintf(
    "awk -F'\\t' 'NR==FNR{S[$1]=1;next} FNR==1||($1 in S)' %s %s",
    shQuote(idf), shQuote(geno_path))
  raw <- data.table::fread(cmd = cmd, data.table = FALSE,
                           sep = "\t", header = TRUE)

  snp_ids <- as.character(raw[[1]])
  g <- as.matrix(raw[, -1, drop = FALSE]); storage.mode(g) <- "numeric"

  # 5. NA-impute (row mean) + drop zero-variance, exactly like load_mayo_seed_snps
  for (i in seq_len(nrow(g))) {
    miss <- is.na(g[i, ])
    if (any(miss)) { mu <- mean(g[i, ], na.rm = TRUE)
                     if (!is.finite(mu)) mu <- 0; g[i, miss] <- mu }
  }
  if (drop_zero_var) {
    # Use sd (not var) so that rows with a single NA-imputed value aren't silently
    # passed through as NA > 0 == NA.  Rows with NA or zero sd are all dropped.
    row_sds <- apply(g, 1, function(x) sd(x, na.rm = TRUE))
    keep <- is.finite(row_sds) & row_sds > 0
  } else {
    keep <- rep(TRUE, nrow(g))
  }
  snp_ids <- snp_ids[keep]; g <- g[keep, , drop = FALSE]

  # 6. restore contiguous pos order, trim to exactly p
  ord <- match(cand, snp_ids); ord <- ord[!is.na(ord)]
  if (length(ord) < p)
    stop("After QC only ", length(ord), " SNPs on chr", chr_sel,
         " — increase buffer or pick another seed.")
  ord <- ord[seq_len(p)]

  result <- data.frame(SNP = snp_ids[ord], g[ord, , drop = FALSE],
                       check.names = FALSE, row.names = NULL)

  if (regularize_ld)
    result <- regularize_seed_snps_ld(result, verbose = verbose)

  result
}

# ── LD regularization: prevents MOSTWAS::simGeno Cholesky failure ─────────────
#
# simGeno computes LD = G_std'G_std/n + I (G_std = apply(G, 1, scale), n × p)
# and calls chol(LD).  The +I ensures min eigenvalue ≥ 1 even when p > n_samples,
# so rank-deficiency is NOT the issue.
#
# The failure mode: if any SNP row in seed_snps has zero or near-zero variance,
# scale() returns NaN for that row, propagating NaN into LD[i,i], causing
# chol() to throw "the leading minor of order i is not positive".
#
# This happens even when drop_zero_var=TRUE because apply(g,1,var) returns NA
# (not 0) when a row has all-identical values after NA imputation, and
# NA > 0 == NA silently keeps the bad row in seed_snps.
#
# Fix: detect any SNP whose sd is zero or near-zero and add a tiny Gaussian
# perturbation.  noise_frac=0.01 means the noise sd is 1% of the median SNP sd,
# which is imperceptible relative to real LD variation.

regularize_seed_snps_ld <- function(seed_snps, min_sd = 1e-6,
                                     noise_frac = 0.01, verbose = TRUE) {
  G   <- as.matrix(seed_snps[, -1, drop = FALSE])   # p × n_samples
  p   <- nrow(G);  n_s <- ncol(G)
  sds <- apply(G, 1, function(x) sd(x, na.rm = TRUE))
  bad <- !is.finite(sds) | sds < min_sd
  if (!any(bad)) return(seed_snps)

  if (verbose)
    message(sprintf(
      "regularize_seed_snps_ld: %d near-constant SNP(s) detected (SNPs: %s) — adding noise",
      sum(bad),
      paste(seed_snps$SNP[bad][seq_len(min(3L, sum(bad)))], collapse = ", ")))

  ref_sd   <- median(sds[!bad & is.finite(sds)], na.rm = TRUE)
  noise_sd <- if (is.finite(ref_sd) && ref_sd > 0) ref_sd * noise_frac else 0.01
  G[bad, ] <- G[bad, ] +
    matrix(rnorm(sum(bad) * n_s, sd = noise_sd), sum(bad), n_s)

  new_df       <- seed_snps
  new_df[, -1] <- G
  new_df
}

simulate_isotwas_corr <- function(dimension, low, high) {
  mat <- matrix(stats::runif(dimension^2, low, high),
                nrow = dimension,
                ncol = dimension)
  diag(mat) <- 1
  tmt <- tcrossprod(mat)
  round(tmt / max(tmt), 3)
}

simulate_isotwas_B <- function(p, p_causal, prop_shared, eqtl_h2, n_tx) {
  B_matrix <- matrix(0, nrow = p, ncol = n_tx)
  n_qtls <- max(1L, floor(p_causal * p))
  which_shared <- sample(seq_len(p), floor(prop_shared * n_qtls))

  for (tx in seq_len(ncol(B_matrix))) {
    if (length(which_shared) > 0L) {
      c_qtls <- sample(setdiff(seq_len(p), which_shared),
                       n_qtls - length(which_shared))
    } else {
      c_qtls <- sample(seq_len(p), n_qtls)
    }
    b_qtls <- numeric(p)
    b_qtls[c(c_qtls, which_shared)] <- stats::rnorm(
      n_qtls,
      mean = 0,
      sd = sqrt(eqtl_h2 / n_qtls)
    )
    B_matrix[, tx] <- b_qtls
  }

  B_matrix
}

simulate_isotwas_prediction_data <- function(
    seed_snps,
    n_qtl,
    p_causal,
    prop_shared,
    eqtl_h2,
    eqtl_nongenetic_corr,
    n_tx,
    seed = NULL,
    L_chol = NULL   # pre-computed Cholesky factor (skips simGeno when provided)
) {
  if (is.null(L_chol)) {
    if (!requireNamespace("MOSTWAS", quietly = TRUE))
      stop("Package 'MOSTWAS' is required for simulate_isotwas_prediction_data()")
  }
  if (!requireNamespace("MixMatrix", quietly = TRUE))
    stop("Package 'MixMatrix' is required for simulate_isotwas_prediction_data()")
  if (!requireNamespace("mvnfast", quietly = TRUE))
    stop("Package 'mvnfast' is required for simulate_isotwas_prediction_data()")

  if (!is.null(seed)) set.seed(seed)
  if (eqtl_h2 + eqtl_nongenetic_corr > 1 + 1e-8)
    stop("Need eqtl_h2 + eqtl_nongenetic_corr <= 1.")

  if (!is.null(L_chol)) {
    # Fast path: pre-computed Cholesky reused across reps when seed_snps is fixed.
    # Skips simGeno's 2× pbapply + crossprod(G) + chol(GRM).
    n_seed <- ncol(L_chol)
    R      <- matrix(rnorm(n_qtl * n_seed), n_qtl, n_seed)
    Z_qtl  <- tcrossprod(R, L_chol)
    Z_qtl  <- as.matrix(scale(Z_qtl))
  } else {
    Z_qtl <- MOSTWAS::simGeno(seed_snps, n_qtl)
  }
  n <- nrow(Z_qtl)
  p <- ncol(Z_qtl)

  B_matrix <- simulate_isotwas_B(
    p = p,
    p_causal = p_causal,
    prop_shared = prop_shared,
    eqtl_h2 = eqtl_h2,
    n_tx = n_tx
  )

  gexpr_genetics <- Z_qtl %*% B_matrix

  V <- simulate_isotwas_corr(dimension = n_tx, low = -0.4, high = 0.4)
  W <- simulate_isotwas_corr(dimension = n, low = -0.02, high = 0.02)

  # When eqtl_nongenetic_corr == 0, skip rmatrixnorm — passing 0*W and 0*V
  # (zero matrices) to rmatrixnorm causes a Cholesky failure because zero
  # matrices are not positive definite.
  if (eqtl_nongenetic_corr > 0) {
    U <- MixMatrix::rmatrixnorm(
      n = 1,
      mean = matrix(0, nrow = n_qtl, ncol = n_tx),
      U = eqtl_nongenetic_corr * W,
      V = eqtl_nongenetic_corr * V
    )
  } else {
    U <- matrix(0, nrow = n_qtl, ncol = n_tx)
  }

  E <- t(mvnfast::rmvn(
    n = n_tx,
    mu = rep(0, n_qtl),
    sigma = (1 - eqtl_h2 - eqtl_nongenetic_corr) * diag(1, nrow = n_qtl)
  ))

  gexpr_tot <- gexpr_genetics + U + E

  snp_ids <- if (!is.null(seed_snps$SNP)) {
    as.character(seed_snps$SNP)
  } else {
    paste0("SNP", seq_len(p))
  }
  sample_ids <- paste0("s", seq_len(n))
  tx_ids <- paste0("Isoform", seq_len(n_tx))

  rownames(Z_qtl) <- sample_ids
  rownames(gexpr_genetics) <- sample_ids
  rownames(U) <- sample_ids
  rownames(E) <- sample_ids
  rownames(gexpr_tot) <- sample_ids

  colnames(Z_qtl) <- snp_ids
  rownames(B_matrix) <- snp_ids
  colnames(B_matrix) <- tx_ids

  colnames(gexpr_genetics) <- tx_ids
  colnames(U) <- tx_ids
  colnames(E) <- tx_ids
  colnames(gexpr_tot) <- tx_ids

  structure(
    list(
      X = Z_qtl,
      Y = gexpr_tot,
      B_true = B_matrix,
      gene_expression = rowSums(gexpr_tot),
      gexpr_genetics = gexpr_genetics,
      U = U,
      E = E,
      V = V,
      W = W,
      seed_snps = seed_snps,
      params = list(
        n_qtl = n_qtl,
        p_causal = p_causal,
        prop_shared = prop_shared,
        eqtl_h2 = eqtl_h2,
        eqtl_nongenetic_corr = eqtl_nongenetic_corr,
        n_tx = n_tx,
        seed = seed
      )
    ),
    class = "IsoTWASSimData"
  )
}

split_isotwas_sim_data <- function(sim_data, n_train, seed = NULL, shuffle = TRUE) {
  if (!inherits(sim_data, "IsoTWASSimData"))
    stop("sim_data must come from simulate_isotwas_prediction_data().")

  n <- nrow(sim_data$X)
  if (n_train <= 0L || n_train >= n)
    stop("n_train must be between 1 and n-1.")

  if (!is.null(seed)) set.seed(seed)
  idx <- if (shuffle) sample.int(n) else seq_len(n)

  train_idx <- idx[seq_len(n_train)]
  test_idx <- idx[-seq_len(n_train)]

  list(
    train = list(
      X = sim_data$X[train_idx, , drop = FALSE],
      Y = sim_data$Y[train_idx, , drop = FALSE],
      gene_expression = sim_data$gene_expression[train_idx],
      ids = rownames(sim_data$X)[train_idx]
    ),
    test = list(
      X = sim_data$X[test_idx, , drop = FALSE],
      Y = sim_data$Y[test_idx, , drop = FALSE],
      gene_expression = sim_data$gene_expression[test_idx],
      ids = rownames(sim_data$X)[test_idx]
    ),
    B_true = sim_data$B_true,
    params = sim_data$params
  )
}

print.IsoTWASSimData <- function(x, ...) {
  cat(sprintf("IsoTWASSimData: n=%d p=%d K=%d\n",
              nrow(x$X), ncol(x$X), ncol(x$Y)))
  invisible(x)
}

generate_isotwas_data_bundle <- function(
    cfg,
    mayo_path = "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt",
    seed_snps = NULL
) {
  if (is.null(seed_snps)) {
    seed_snps <- load_mayo_seed_snps(path = mayo_path, n_snps = cfg$p)
  }

  sim <- simulate_isotwas_prediction_data(
    seed_snps = seed_snps,
    n_qtl = cfg$n,
    p_causal = cfg$p_c,
    prop_shared = cfg$p_s,
    eqtl_h2 = cfg$h2,
    eqtl_nongenetic_corr = cfg$sigma_h,
    n_tx = cfg$K,
    seed = cfg$seed
  )

  make_data_bundle_from_raw(
    X = sim$X,
    Y_raw = sim$Y,
    B_total = sim$B_true,
    B_sparse = sim$B_true,
    cfg = cfg
  )
}

generate_benchmark_bundle <- function(
    cfg,
    sim_source = c("isotwas", "ar"),   # DEFAULT = isotwas (Simulation Policy)
    mayo_path = "/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt",
    seed_snps = NULL
) {
  sim_source <- match.arg(sim_source)
  if (sim_source == "ar") {
    return(generate_data(cfg))
  }
  generate_isotwas_data_bundle(cfg = cfg, mayo_path = mayo_path, seed_snps = seed_snps)
}
