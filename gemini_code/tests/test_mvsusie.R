library(mvsusieR)
set.seed(123)

n <- 400
p <- 200
K <- 3

cat("Simulating data... (n=400, p=200, K=3)\n")
# Simulate X and Y
X <- matrix(rnorm(n*p), n, p)
R <- cor(X)

# Simulate 2 causal SNPs
beta <- matrix(0, p, K)
beta[10, ] <- c(0.5, 0.6, 0.4)  # Shared causal SNP
beta[20, ] <- c(0.8, -0.7, 0)   # Pleiotropic but not all traits

Y <- X %*% beta + matrix(rnorm(n*K), n, K)

# Calculate Z scores manually
Z <- matrix(0, p, K)
for (k in 1:K) {
  for (j in 1:p) {
    fit <- lm(Y[,k] ~ X[,j])
    Z[j,k] <- coef(summary(fit))[2, "t value"]
  }
}

cat("\n======================================================\n")
cat("TEST 1: Running mvsusie_rss WITHOUT prior_variance\n")
cat("======================================================\n")
res1 <- tryCatch({
  mvsusie_rss(Z, R, N=n, L=5)
}, error = function(e) {
  cat("❌ ERROR CAUGHT: ", conditionMessage(e), "\n")
  return(NULL)
})


cat("\n======================================================\n")
cat("TEST 2: Running mvsusie_rss WITH create_mixture_prior\n")
cat("======================================================\n")
prior <- create_mixture_prior(R=ncol(Z))
res2 <- tryCatch({
  mvsusie_rss(Z, R, N=n, L=5, prior_variance=prior)
}, error = function(e) {
  cat("❌ ERROR CAUGHT: ", conditionMessage(e), "\n")
  return(NULL)
})

if (!is.null(res2)) {
  cat("✅ Success! mvsusie_rss completed.\n")
  
  # Extract PIP
  pip <- res2$pip
  
  cat(sprintf("\nPIP of Causal SNP 1 (Index 10) = %.4f\n", pip[10]))
  cat(sprintf("PIP of Causal SNP 2 (Index 20) = %.4f\n", pip[20]))
  
  cat("\nTop 5 SNPs by PIP:\n")
  top_idx <- order(pip, decreasing = TRUE)[1:5]
  for (idx in top_idx) {
    cat(sprintf("  SNP %d : PIP = %.4f\n", idx, pip[idx]))
  }
}
