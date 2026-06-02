# utils.R — small shared helpers used across smipR

# Soft-threshold scalar or vector
soft_threshold <- function(z, alpha) {
  sign(z) * pmax(abs(z) - alpha, 0)
}

# Safe symmetric matrix from upper + lower average
symmetrise <- function(M) 0.5 * (M + t(M))

# Stable pseudoinverse of a PSD matrix via eigen-decomposition
safe_inverse_psd <- function(Sigma, tol = 1e-10) {
  Sigma <- symmetrise(Sigma)
  ev    <- eigen(Sigma, symmetric = TRUE)
  keep  <- ev$values > tol * max(ev$values)
  if (!any(keep)) return(diag(nrow(Sigma)))
  ev$vectors[, keep, drop = FALSE] %*%
    diag(1 / ev$values[keep], sum(keep)) %*%
    t(ev$vectors[, keep, drop = FALSE])
}

# Oracle Approximating Shrinkage (Chen et al. 2010) toward (tr(S)/K)*I
shrink_covariance_oas <- function(S, n, epsilon = 1e-6) {
  S  <- symmetrise(S)
  K  <- nrow(S)
  trS  <- sum(diag(S))
  trS2 <- sum(diag(S %*% S))
  mu   <- trS / K
  num  <- (1 - 2 / K) * trS2 + trS^2
  den  <- (n + 1 - 2 / K) * (trS2 - trS^2 / K)
  rho  <- if (den < 1e-12) 1 else min(max(num / den, 0), 1)
  (1 - rho) * S + rho * mu * diag(K) + epsilon * diag(K)
}

# Diagonal shrinkage fallback: (1-eta)*S + eta*diag(S) + eps*I
shrink_covariance_diag <- function(S, eta = 0.1, epsilon = 1e-6) {
  S <- symmetrise(S)
  K <- nrow(S)
  (1 - eta) * S + eta * diag(diag(S)) + epsilon * diag(K)
}

shrink_covariance <- function(S, method = "oas", n = NULL, eta = 0.1, epsilon = 1e-6) {
  if (method == "oas") {
    if (is.null(n)) stop("shrink_covariance(method='oas') requires n")
    shrink_covariance_oas(S, n, epsilon)
  } else {
    shrink_covariance_diag(S, eta, epsilon)
  }
}

# Maximum eigenvalue (Lipschitz constant helper)
max_eigenvalue <- function(M, floor = 1e-3) {
  if (nrow(M) == 1L) return(abs(M[1, 1]) + floor)
  max(abs(eigen(M, symmetric = TRUE, only.values = TRUE)$values)) + floor
}

# Horizontal rule printer
hr <- function(title = "", width = 72) {
  if (nchar(title) == 0) {
    cat(strrep("─", width), "\n")
  } else {
    pad <- (width - nchar(title) - 2L) %/% 2L
    cat(strrep("─", pad), title,
        strrep("─", width - pad - nchar(title) - 2L), "\n")
  }
}
