# simulation.R — isoTWAS canonical DGP, DataBundle, scenario factories
#
# Exact R port of smip/simulation.py.
# Sufficient statistics use the (n-1) denominator to match R conventions.
# All matrix dimensions: X = n×p, Y = n×K, B = p×K, R = p×p, C = p×K, S = K×K.

# ── Genotype generation ────────────────────────────────────────────────────────

ar1_block_genotypes <- function(n, p, rho, block_size = 5, rng = NULL) {
  if (is.null(rng)) rng <- list(state = NULL)
  X       <- matrix(0, n, p)
  n_blocks <- ceiling(p / block_size)
  for (b in seq_len(n_blocks)) {
    start <- (b - 1L) * block_size + 1L
    end   <- min(start + block_size - 1L, p)
    X[, start] <- rnorm(n)
    if (end > start) {
      for (j in seq(start + 1L, end)) {
        X[, j] <- rho * X[, j - 1L] + sqrt(max(1 - rho^2, 0)) * rnorm(n)
      }
    }
  }
  # Standardise columns (ddof=1 equivalent: scale(ddof=0) but R scale uses n-1)
  X <- scale(X)
  X[is.nan(X)] <- 0
  X
}

# ── Proper PD correlation matrix (diag = 1 exactly) ──────────────────────────

make_correlation_matrix <- function(d, rho_scale = 0.4) {
  repeat {
    A          <- matrix(runif(d * d, -rho_scale, rho_scale), d, d)
    A          <- (A + t(A)) / 2
    diag(A)    <- 0
    M          <- diag(d) + A
    min_ev     <- min(eigen(M, symmetric = TRUE, only.values = TRUE)$values)
    if (min_ev < 1e-6) M <- M + (1e-6 - min_ev) * diag(d)
    d_inv      <- 1 / sqrt(diag(M))
    V          <- (d_inv * M) * rep(d_inv, each = d)   # D M D
    diag(V)    <- 1
    if (min(eigen(V, symmetric = TRUE, only.values = TRUE)$values) > 0) return(V)
  }
}

# ── Correlated non-genetic noise U ────────────────────────────────────────────

sample_U_canonical <- function(n, K, sigma_h) {
  V       <- make_correlation_matrix(K, rho_scale = 0.4)
  Sigma_U <- sigma_h * V
  L       <- tryCatch(t(chol(Sigma_U)),
                      error = function(e) diag(sqrt(pmax(diag(Sigma_U), 0))))
  U       <- matrix(rnorm(n * K), n, K) %*% t(L)
  list(U = U, V = V)
}

# ── Effect-size model (exact port of isoTWAS simB) ────────────────────────────

simB_isotwas <- function(p, K, p_causal, p_shared, h2) {
  B       <- matrix(0, p, K)
  n_qtls  <- max(1L, floor(p_causal * p))
  n_shared <- floor(p_shared * n_qtls)
  effect_sd <- sqrt(h2 / n_qtls)

  which_shared <- if (n_shared > 0)
    sample.int(p, n_shared, replace = FALSE) else integer(0)
  complement <- setdiff(seq_len(p), which_shared)
  n_specific <- n_qtls - n_shared

  for (k in seq_len(K)) {
    c_qtls <- if (n_specific > 0 && length(complement) >= n_specific)
      sample(complement, n_specific, replace = FALSE) else head(complement, n_specific)
    causal_idx <- c(c_qtls, which_shared)
    if (length(causal_idx) > 0)
      B[causal_idx, k] <- rnorm(length(causal_idx), 0, effect_sd)
  }
  B
}

# ── Sufficient statistics (n-1 denominator) ────────────────────────────────────

compute_sufficient_stats <- function(X, Y) {
  denom <- nrow(X) - 1L
  R     <- crossprod(X) / denom
  C     <- crossprod(X, Y) / denom
  S     <- crossprod(Y) / denom
  list(R = R, C = C, S = S)
}

# ── SimConfig constructor (returns a named list) ────────────────────────────────

sim_config <- function(K = 5, p = 500, n = 500,
                       p_c = 0.01, p_s = 0.5,
                       h2 = 0.10, sigma_h = 0.0,
                       rho = 0.6, block_size = 5,
                       seed = NULL) {
  total <- h2 + sigma_h
  if (total > 1 + 1e-8)
    stop(sprintf("h2 + sigma_h = %.4f > 1.0", total))
  structure(
    list(K = K, p = p, n = n, p_c = p_c, p_s = p_s,
         h2 = h2, sigma_h = sigma_h,
         rho = rho, block_size = block_size, seed = seed),
    class = "SimConfig"
  )
}

print.SimConfig <- function(x, ...) {
  cat(sprintf(
    "SimConfig: n=%d p=%d K=%d p_c=%.2f p_s=%.2f h2=%.2f sigma_h=%.2f rho=%.2f\n",
    x$n, x$p, x$K, x$p_c, x$p_s, x$h2, x$sigma_h, x$rho))
}

# ── make_data_bundle_from_raw: standardise Y, compute stats, return DataBundle ──

make_data_bundle_from_raw <- function(X, Y_raw, B_total, B_sparse = B_total, cfg = NULL) {
  Y_mu  <- colMeans(Y_raw)
  Y_std <- apply(Y_raw, 2, sd)
  Y_std[Y_std < 1e-10] <- 1
  Y     <- scale(Y_raw, center = Y_mu, scale = Y_std)

  B_true_std   <- sweep(B_total,  2, Y_std, "/")
  B_sparse_std <- sweep(B_sparse, 2, Y_std, "/")
  ss <- compute_sufficient_stats(X, Y)

  structure(
    list(R = ss$R, C = ss$C, S = ss$S,
         B_true = B_true_std, B_sparse = B_sparse_std,
         B_true_raw = B_total, B_sparse_raw = B_sparse,
         n = nrow(X), X = X, Y = Y, Y_raw = Y_raw, config = cfg),
    class = "DataBundle"
  )
}

# ── generate_data: full DGP pipeline → DataBundle ─────────────────────────────

generate_data <- function(cfg) {
  if (!is.null(cfg$seed)) set.seed(cfg$seed)

  n <- cfg$n; p <- cfg$p; K <- cfg$K
  sigma_e2 <- max(0, 1 - cfg$h2 - cfg$sigma_h)

  # Step 1: genotype matrix
  X <- ar1_block_genotypes(n, p, cfg$rho, cfg$block_size)

  # Step 2: sparse effect matrix
  B_sparse <- simB_isotwas(p, K, cfg$p_c, cfg$p_s, cfg$h2)
  B_total  <- B_sparse

  # Step 3: two-component noise
  U <- if (cfg$sigma_h > 0) {
    res <- sample_U_canonical(n, K, cfg$sigma_h); res$U
  } else matrix(0, n, K)
  E <- if (sigma_e2 > 0) matrix(rnorm(n * K, sd = sqrt(sigma_e2)), n, K) else matrix(0, n, K)

  # Step 4: raw phenotype
  Y_raw <- X %*% B_total + U + E

  make_data_bundle_from_raw(X, Y_raw, B_total, B_sparse, cfg)
}

print.DataBundle <- function(x, ...) {
  cat(sprintf("DataBundle: n=%d  p=%d  K=%d\n",
              x$n, nrow(x$R), ncol(x$C)))
}

# ── Scenario factories ────────────────────────────────────────────────────────

scenario_D_configs <- function(K = 5, dev_mode = FALSE) {
  if (dev_mode) {
    n_vals  <- 500
    ps_vals <- c(0.0, 1.0)
    pc_vals <- 0.01
    h2_vals <- 0.10
    sh_vals <- 0.10
  } else {
    n_vals  <- c(200, 500)
    ps_vals <- c(0.0, 0.5, 1.0)
    pc_vals <- c(0.01, 0.05)
    h2_vals <- c(0.05, 0.10, 0.25)
    sh_vals <- c(0.10, 0.25)
  }
  configs <- list()
  for (n   in n_vals)
  for (ps  in ps_vals)
  for (pc  in pc_vals)
  for (h2  in h2_vals)
  for (sh  in sh_vals) {
    configs <- c(configs, list(
      sim_config(K = K, p = 500, n = n,
                 p_c = pc, p_s = ps,
                 h2 = h2, sigma_h = sh,
                 rho = 0.6, block_size = 5)
    ))
  }
  configs
}

scenario_A <- function(n = 500, K = 5, n_rep = 50, base_seed = 0) {
  cfg <- sim_config(K = K, p = 500, n = n, p_c = 0.01, p_s = 1.0,
                    h2 = 0.10, sigma_h = 0.0, rho = 0.8, block_size = 10)
  lapply(seq_len(n_rep), function(i) {
    cfg$seed <- base_seed + i - 1L; generate_data(cfg)
  })
}

scenario_B <- function(n = 500, K = 5, n_rep = 50, sigma_h = 0.25, base_seed = 100) {
  cfg <- sim_config(K = K, p = 500, n = n, p_c = 0.05, p_s = 0.5,
                    h2 = 0.10, sigma_h = sigma_h, rho = 0.5, block_size = 5)
  lapply(seq_len(n_rep), function(i) {
    cfg$seed <- base_seed + i - 1L; generate_data(cfg)
  })
}

scenario_C <- function(n = 500, K = 5, n_rep = 100, base_seed = 200) {
  cfg <- sim_config(K = K, p = 500, n = n, p_c = 0.01, p_s = 0.0,
                    h2 = 0.05, sigma_h = 0.10, rho = 0.85, block_size = 15)
  lapply(seq_len(n_rep), function(i) {
    cfg$seed <- base_seed + i - 1L; generate_data(cfg)
  })
}
