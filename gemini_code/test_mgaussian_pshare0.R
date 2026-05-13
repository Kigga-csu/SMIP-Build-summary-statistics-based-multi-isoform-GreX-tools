library(glmnet)
set.seed(42)

# Generate Data
n <- 500
p <- 100
K <- 3

X <- matrix(rnorm(n * p), n, p)

# p_share = 0: each isoform gets 3 UNIQUE causal SNPs
B_true <- matrix(0, p, K)
B_true[1:3, 1] <- c(1.5, -1.2, 0.8)
B_true[4:6, 2] <- c(-1.0, 1.4, -0.9)
B_true[7:9, 3] <- c(0.7, -1.1, 1.3)

Y_clean <- X %*% B_true
Y <- Y_clean + matrix(rnorm(n * K, sd=0.5), n, K)

# 1. Univariate EN (alpha=0.5)
B_uni <- matrix(0, p, K)
for(k in 1:K) {
    fit_uni <- cv.glmnet(X, Y[,k], family="gaussian", alpha=0.5)
    cf <- as.vector(coef(fit_uni, s="lambda.min")[-1])
    B_uni[,k] <- cf
}

# 2. Multivariate EN (mgaussian, alpha=0.5)
fit_multi <- cv.glmnet(X, Y, family="mgaussian", alpha=0.5)
cf_multi <- coef(fit_multi, s="lambda.min")
B_multi <- cbind(cf_multi[[1]][-1], cf_multi[[2]][-1], cf_multi[[3]][-1])

# Evaluation
cat("\n--- Unviariate EN (Isoform 1 Causal SNPs 1-3) ---\n")
print(B_uni[1:10, ])

cat("\n--- Multivariate mgaussian (Isoform 1 Causal SNPs 1-3) ---\n")
print(B_multi[1:10, ])

# R2 on training set
cat("\n--- R2 Comparison ---\n")
r2_uni <- sapply(1:K, function(k) cor(Y[,k], X %*% B_uni[,k])^2)
r2_multi <- sapply(1:K, function(k) cor(Y[,k], X %*% B_multi[,k])^2)
cat("Univariate Mean R2: ", mean(r2_uni), "\n")
cat("Multivariate Mean R2: ", mean(r2_multi), "\n")

# False Positives per Isoform
cat("\n--- False Positives ---\n")
fp_uni <- sum(B_uni[10:100, ] != 0)
fp_multi <- sum(B_multi[10:100, ] != 0)
cat("Univariate Total FPs: ", fp_uni, "\n")
cat("Multivariate Total FPs: ", fp_multi, "\n")

# Off-target FPs (e.g., SNP 4-6 on Isoform 1)
cat("Off-target FPs for Isoform 1 (Uni): ", sum(B_uni[4:100, 1] != 0), "\n")
cat("Off-target FPs for Isoform 1 (Multi): ", sum(B_multi[4:100, 1] != 0), "\n")

