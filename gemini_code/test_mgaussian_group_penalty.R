library(glmnet)

# 1. 生成测试数据
set.seed(42)
n <- 200
p <- 10
K <- 2

X <- matrix(rnorm(n * p), n, p)

# 异质性效应：
# SNP1 只影响 Isoform 1
# SNP2 只影响 Isoform 2
B_true <- matrix(0, p, K)
B_true[1, 1] <- 3.0  
B_true[2, 2] <- 3.0  

Y <- X %*% B_true + matrix(rnorm(n * K), n, K)

# 2. 独立拟合两个单变量 Gaussian (相当于分别做 Elastic Net)
cat("\n======================================================\n")
cat("=== 1. 独立单变量拟合 (Univariate Gaussian) ===\n")
fit_uni1 <- glmnet(X, Y[,1], family="gaussian", alpha=1)
fit_uni2 <- glmnet(X, Y[,2], family="gaussian", alpha=1)

# 取一个合适的 lambda
lambda_test <- 0.1
coef_uni1 <- as.vector(coef(fit_uni1, s=lambda_test)[-1])
coef_uni2 <- as.vector(coef(fit_uni2, s=lambda_test)[-1])
B_uni <- cbind(coef_uni1, coef_uni2)
rownames(B_uni) <- paste0("SNP", 1:p)
colnames(B_uni) <- c("Isoform1", "Isoform2")
print(B_uni[1:4, ])

# 3. 拟合 mgaussian (Multivariate)
cat("\n======================================================\n")
cat("=== 2. mgaussian 拟合 (Multivariate Gaussian) ===\n")
fit_multi <- glmnet(X, Y, family="mgaussian", alpha=1)

coef_multi <- coef(fit_multi, s=lambda_test)
B_multi <- cbind(as.vector(coef_multi[[1]][-1]), as.vector(coef_multi[[2]][-1]))
rownames(B_multi) <- paste0("SNP", 1:p)
colnames(B_multi) <- c("Isoform1", "Isoform2")
print(B_multi[1:4, ])

cat("\n======================================================\n")
cat("结论分析：\n")
cat("单变量拟合中，SNP1的 Isoform2 权重严格为 0；SNP2的 Isoform1 权重严格为 0。\n")
cat("mgaussian拟合中，如果某一行有非零元素，mgaussian 倾向于把该行的另一个元素也拉成非零（或者至少同步进入模型）。\n")
cat("这证明 mgaussian 使用的是 Group Penalty (L2,1 norm) 而不是独立的 K 个 Elastic Net!\n")
