# optim.R — FISTA solver for sparse-group penalised multivariate regression
#
# Port of smip/optim.py.
# Solves: min_B  0.5*tr{(B'RB - 2B'C)Omega} + lambda_r/2*tr(B'B Omega)
#               + lambda_g * sum_i ||B[i,]||_2
#               + lambda_s * sum_{i,k} |B[i,k]|

# ── Proximal operator for sparse-group row penalty ────────────────────────────
#
# 1. Element-wise soft-threshold by lambda_s/L  → W
# 2. Row group soft-threshold by lambda_g/L     → B

prox_sparse_group_rows <- function(Z, alpha_l1, alpha_group) {
  # Step 1: element-wise soft threshold
  W <- soft_threshold(Z, alpha_l1)

  # Step 2: row-wise group shrink
  row_norms <- sqrt(rowSums(W^2))
  B <- matrix(0, nrow(W), ncol(W))
  mask <- row_norms > alpha_group
  if (any(mask)) {
    scale <- 1 - alpha_group / row_norms[mask]
    B[mask, ] <- scale * W[mask, , drop = FALSE]
  }
  B
}

# ── FISTA solver ──────────────────────────────────────────────────────────────

fit_sparse_group_fista <- function(R, C, Omega,
                                   lambda_g, lambda_s, lambda_r = 0,
                                   max_iter = 5000, tol = 1e-6,
                                   warm_start = NULL) {
  p <- nrow(C); K <- ncol(C)

  # Lipschitz constant: L = lambda_max(R) * lambda_max(Omega) + lambda_r * lambda_max(Omega)
  L_R     <- max_eigenvalue(R)
  L_Omega <- max_eigenvalue(Omega)
  L       <- L_R * L_Omega + lambda_r * L_Omega

  B <- if (!is.null(warm_start)) warm_start else matrix(0, p, K)
  Y <- B
  t_k <- 1

  obj_trace <- numeric(max_iter)
  converged <- FALSE

  for (i in seq_len(max_iter)) {
    B_old <- B

    # Gradient step at Y
    grad <- grad_fixed_omega(Y, R, C, Omega, lambda_r)
    Z    <- Y - grad / L

    # Proximal step
    B <- prox_sparse_group_rows(Z, alpha_l1 = lambda_s / L, alpha_group = lambda_g / L)

    # Objective
    smooth  <- loss_fixed_omega(B, R, C, Omega, lambda_r)
    pen_g   <- lambda_g * sum(sqrt(rowSums(B^2)))
    pen_s   <- lambda_s * sum(abs(B))
    obj     <- smooth + pen_g + pen_s
    obj_trace[i] <- obj

    # Convergence
    if (i > 1) {
      rel_obj <- abs(obj_trace[i - 1] - obj) / (1e-8 + abs(obj_trace[i - 1]))
      if (rel_obj < tol) { converged <- TRUE; break }
    }

    # FISTA momentum
    t_next <- (1 + sqrt(1 + 4 * t_k^2)) / 2
    Y  <- B + ((t_k - 1) / t_next) * (B - B_old)
    t_k <- t_next
  }

  list(
    B           = B,
    diagnostics = list(
      iterations     = i,
      converged      = converged,
      final_objective = obj_trace[i],
      L              = L
    )
  )
}
