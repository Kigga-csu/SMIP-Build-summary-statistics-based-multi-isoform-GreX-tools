library(mvsusieR)
library(susieR)
set.seed(42)

n <- 600
p <- 200
K <- 5

cat("Simulating data... (n=600, p=200, K=5)\n")
# Simulate X
X <- matrix(rnorm(n*p), n, p)
R <- cor(X)

# Simulate 1 weak pleiotropic causal SNP (Index 50)
beta <- matrix(0, p, K)
weak_effect <- 0.07
beta[50, ] <- rep(weak_effect, K)  

# Add noise
Y <- X %*% beta + matrix(rnorm(n*K, mean=0, sd=1), n, K)

# Calculate Z scores
Z <- matrix(0, p, K)
for (k in 1:K) {
  for (j in 1:p) {
    fit <- lm(Y[,k] ~ X[,j])
    Z[j,k] <- coef(summary(fit))[2, "t value"]
  }
}

cat("\n======================================================\n")
cat("TEST 1: Univariate SuSiE (1 - prod(1 - pip_k))\n")
cat("======================================================\n")
uni_pip_combined <- rep(0, p)
for (k in 1:K) {
  res_uni <- susie_rss(z = Z[,k], R = R, n = n, L = 5)
  pip_k <- susie_get_pip(res_uni)
  uni_pip_combined <- 1 - (1 - uni_pip_combined) * (1 - pip_k)
  cat(sprintf("  Trait %d: PIP of SNP 50 = %.4f\n", k, pip_k[50]))
}
cat(sprintf("\n=> COMBINED Uni-SuSiE PIP for SNP 50 = %.4f\n", uni_pip_combined[50]))


cat("\n======================================================\n")
cat("TEST 2: Multivariate SuSiE (mvsusie_rss)\n")
cat("======================================================\n")
prior <- create_mixture_prior(R=K)
res_mv <- mvsusie_rss(Z, R, N=n, L=5, prior_variance=prior)
mv_pip <- res_mv$pip

cat(sprintf("\n=> MvSuSiE PIP for SNP 50 = %.4f\n", mv_pip[50]))

cat("\nComparison Summary for Causal SNP 50:\n")
cat(sprintf("Uni-SuSiE Combined PIP: %.4f\n", uni_pip_combined[50]))
cat(sprintf("MvSuSiE PIP:            %.4f\n", mv_pip[50]))

if (mv_pip[50] > uni_pip_combined[50]) {
  cat("\n✅ SUCCESS: MvSuSiE successfully borrowed information across traits to boost the weak pleiotropic signal!\n")
} else {
  cat("\n⚠️ Result: MvSuSiE did not score higher than combined Uni-SuSiE in this specific random seed.\n")
}
