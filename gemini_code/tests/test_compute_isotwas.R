suppressMessages(library(isotwas))
suppressMessages(library(data.table))

set.seed(42)
N <- 100
P <- 50
K <- 3

# Simulate some basic data
X <- matrix(rnorm(N * P), nrow=N, ncol=P)
colnames(X) <- paste0("SNP_", 1:P)
rownames(X) <- paste0("Sample_", 1:N)

Y <- matrix(rnorm(N * K), nrow=N, ncol=K)
colnames(Y) <- paste0("TX_", 1:K)
rownames(Y) <- paste0("Sample_", 1:N)

# Add some signal
B <- matrix(0, nrow=P, ncol=K)
B[1, 1] <- 1.0
B[1, 2] <- 0.5
B[2, 3] <- 1.5

Y <- X %*% B + matrix(rnorm(N * K, 0, 0.5), nrow=N, ncol=K)

# We need Y.rep (bootstrapped replicates) for full compute_isotwas
Y_rep_list <- lapply(1:5, function(i) jitter(Y))
Y_rep <- do.call(rbind, Y_rep_list)
rownames(Y_rep) <- rep(rownames(Y), 5)
colnames(Y_rep) <- colnames(Y)

print("Running compute_isotwas with multiple methods...")
res <- compute_isotwas(
  X = X,
  Y = Y,
  Y.rep = Y_rep,
  R = 5,
  id = rownames(Y_rep),
  method = c("mrce_lasso", "sgl", "univariate"),
  run_all = FALSE,
  return_all = TRUE,
  verbose = TRUE,
  seed = 42
)

print(res$comparison)
