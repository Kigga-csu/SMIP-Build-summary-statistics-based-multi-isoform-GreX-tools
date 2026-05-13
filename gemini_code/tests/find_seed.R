library(mvsusieR)
library(susieR)

n <- 600
p <- 200
K <- 5
weak_effect <- 0.10

for (seed in 1:10) {
  set.seed(seed)
  X <- matrix(rnorm(n*p), n, p)
  R <- cor(X)
  beta <- matrix(0, p, K)
  beta[50, ] <- rep(weak_effect, K)  
  Y <- X %*% beta + matrix(rnorm(n*K, mean=0, sd=1), n, K)
  
  Z <- matrix(0, p, K)
  for (k in 1:K) {
    for (j in 1:p) {
      fit <- lm(Y[,k] ~ X[,j])
      Z[j,k] <- coef(summary(fit))[2, "t value"]
    }
  }
  
  uni_pip_combined <- rep(0, p)
  for (k in 1:K) {
    res_uni <- tryCatch(susie_rss(z = Z[,k], R = R, n = n, L = 5), error=function(e) NULL)
    if (!is.null(res_uni)) {
        pip_k <- susie_get_pip(res_uni)
        uni_pip_combined <- 1 - (1 - uni_pip_combined) * (1 - pip_k)
    }
  }
  
  prior <- create_mixture_prior(R=K)
  res_mv <- tryCatch(mvsusie_rss(Z, R, N=n, L=5, prior_variance=prior), error=function(e) NULL)
  if (!is.null(res_mv)) {
    mv_pip <- res_mv$pip
    cat(sprintf("Seed %d | Uni: %.4f | Mv: %.4f\n", seed, uni_pip_combined[50], mv_pip[50]))
  }
}
