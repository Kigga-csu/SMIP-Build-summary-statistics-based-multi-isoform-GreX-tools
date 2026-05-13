library(susieR)
library(MASS)

set.seed(202)

cat("Simulating high-LD summary statistics...\n")
n_train <- 500
n_test <- 500
p <- 50

# Extreme LD
Sigma <- matrix(0.999, p, p)
diag(Sigma) <- 1.0

X_train <- scale(mvrnorm(n_train, rep(0, p), Sigma))
X_test  <- scale(mvrnorm(n_test,  rep(0, p), Sigma))
R_train <- cor(X_train)

beta_true <- rep(0, p)
beta_true[1:3] <- c(0.4, 0.4, 0.4)

Y_train <- scale(X_train %*% beta_true + rnorm(n_train, sd=0.5))
Y_test  <- scale(X_test  %*% beta_true + rnorm(n_test, sd=0.5))

C <- as.vector(cor(X_train, Y_train))
Z <- C * sqrt(n_train - 2) / sqrt(1 - C^2)

res <- susie_rss(z=Z, R=R_train, n=n_train, L=5)
pip <- susie_get_pip(res)
PM <- coef(res)[-1] 

# Force select top 10 SNPs to guarantee high collinearity in Stage 2
act <- order(pip, decreasing=TRUE)[1:10]
cat(sprintf("Active Set Size: %d SNPs (Top PIPs)\n", length(act)))

R_act <- R_train[act, act]
C_act <- C[act]

get_r2 <- function(b_full) {
  pred <- X_test %*% b_full
  1 - sum((Y_test - pred)^2) / sum(Y_test^2)
}

# ==========================================
# Strategy A: Raw SuSiE Posterior Means
# ==========================================
r2_A <- get_r2(PM)
norm_A <- sqrt(sum(PM^2))

# ==========================================
# Strategy B: Naive Ridge (lambda = 0.0001)
# ==========================================
B_naive <- solve(R_act + 0.0001 * diag(length(act))) %*% C_act
B_full_B <- rep(0, p); B_full_B[act] <- B_naive
r2_B <- get_r2(B_full_B)
norm_B <- sqrt(sum(B_full_B^2))

# ==========================================
# Strategy C: GCV Tuned Ridge
# ==========================================
lambdas <- 10^seq(-4, 3, length=100)
best_gcv <- Inf; best_lam <- NA; best_B <- NA

eigen_R <- eigen(R_act)
d <- eigen_R$values

for (lam in lambdas) {
  B_lam <- solve(R_act + lam * diag(length(act))) %*% C_act
  rss <- 1 - 2*sum(C_act * B_lam) + sum(B_lam * (R_act %*% B_lam))
  tr_H <- sum(d / (d + lam))
  gcv <- rss / (1 - tr_H / n_train)^2
  
  if (gcv < best_gcv) {
    best_gcv <- gcv; best_lam <- lam; best_B <- B_lam
  }
}

B_full_C <- rep(0, p); B_full_C[act] <- best_B
r2_C <- get_r2(B_full_C)
norm_C <- sqrt(sum(B_full_C^2))

cat("\n=================================================================\n")
cat(sprintf("Strategy A (Raw SuSiE PM)      : R2 = %7.4f | ||B||_2 = %7.4f\n", r2_A, norm_A))
cat(sprintf("Strategy B (Naive Ridge 1e-4)  : R2 = %7.4f | ||B||_2 = %7.4f\n", r2_B, norm_B))
cat(sprintf("Strategy C (GCV Tuned Ridge)   : R2 = %7.4f | ||B||_2 = %7.4f | Best Lam = %7.4f\n", r2_C, norm_C, best_lam))
cat("=================================================================\n")
