library(mvsusieR)
library(susieR)

cat("Loading data...\n")
X <- as.matrix(read.csv("sim_X.csv"))
Y <- as.matrix(read.csv("sim_Y.csv"))
B_true <- as.matrix(read.csv("sim_B.csv"))

n_train <- 500
X_train <- X[1:n_train, ]
Y_train <- Y[1:n_train, ]
X_test  <- X[(n_train+1):nrow(X), ]
Y_test  <- Y[(n_train+1):nrow(Y), ]

# standardize
X_train <- scale(X_train)
Y_train <- scale(Y_train)
X_test  <- scale(X_test, center=attr(X_train, "scaled:center"), scale=attr(X_train, "scaled:scale"))
Y_test  <- scale(Y_test, center=attr(Y_train, "scaled:center"), scale=attr(Y_train, "scaled:scale"))

K <- ncol(Y_train)
p <- ncol(X_train)

# Summary stats
R <- cor(X_train)
Z <- matrix(0, p, K)
C <- matrix(0, p, K)
for (k in 1:K) {
  for (j in 1:p) {
    fit <- lm(Y_train[,k] ~ X_train[,j])
    Z[j,k] <- coef(summary(fit))[2, "t value"]
    C[j,k] <- cor(Y_train[,k], X_train[,j])
  }
}

cat("True Out-of-sample R2 of true B (assuming standardized):\n")
pred_true <- X_test %*% B_true
r2_true <- 1 - colSums((Y_test - pred_true)^2) / colSums(Y_test^2)
print(r2_true)

cat("\nRunning mvsusie_rss...\n")
prior <- create_mixture_prior(R=K)
res <- mvsusie_rss(Z, R, N=n_train, L=10, prior_variance=prior)

# Extract coef
# mvsusieR coef() function usually returns coefficients. Let's see its structure.
cf <- coef(res)
if (is.list(cf)) {
  # It might be a list of matrices
  B_est <- cf[[1]] # just taking something
  cat("coef is list\n")
} else {
  B_est <- cf
}

# Usually mvsusie coef is p x K
# If intercept is included, it's (p+1) x K
if (nrow(B_est) == p + 1) {
  B_est <- B_est[-1, ]
}

# The effect sizes returned by mvsusie_rss on Z-scores:
# We need to divide by sqrt(n) to put them on correlation scale!
# Actually, let's just see their norm
cat("Norm of B_est:\n")
print(sqrt(sum(B_est^2)))
cat("Number of non-zeros:\n")
print(sum(B_est != 0))

cat("Max PIPs:\n")
print(head(sort(res$pip, decreasing=TRUE)))

# convert to C scale and evaluate R2
B_c <- B_est / sqrt(n_train)
pred_est <- X_test %*% B_c
r2_est <- 1 - colSums((Y_test - pred_est)^2) / colSums(Y_test^2)

cat("\nOut-of-sample R2 of MvSuSiE posterior means:\n")
print(r2_est)
