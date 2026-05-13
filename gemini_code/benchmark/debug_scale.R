library(mvsusieR)
X <- as.matrix(read.csv("sim_X.csv"))
Y <- as.matrix(read.csv("sim_Y.csv"))
B_true <- as.matrix(read.csv("sim_B.csv"))
n_train <- 500
X_train <- scale(X[1:n_train, ]); Y_train <- scale(Y[1:n_train, ])
X_test  <- scale(X[(n_train+1):nrow(X), ]); Y_test  <- scale(Y[(n_train+1):nrow(Y), ])

K <- ncol(Y_train); p <- ncol(X_train)
R <- cor(X_train); Z <- matrix(0, p, K)
for(k in 1:K) for(j in 1:p) Z[j,k] <- coef(summary(lm(Y_train[,k] ~ X_train[,j])))[2, "t value"]

prior <- create_mixture_prior(R=K)
res <- mvsusie_rss(Z, R, N=n_train, L=5, prior_variance=prior)

cf <- coef(res)
if(is.list(cf)) B_est <- cf[[1]] else B_est <- cf
if(nrow(B_est) == p+1) B_est <- B_est[-1, ]

get_r2 <- function(B) 1 - colSums((Y_test - X_test %*% B)^2)/colSums(Y_test^2)

cat("True B R2: \n"); print(get_r2(B_true))
cat("\nB_est R2: \n"); print(get_r2(B_est))
cat("\nB_est * sqrt(n) R2: \n"); print(get_r2(B_est * sqrt(n_train)))
cat("\nB_est / sqrt(n) R2: \n"); print(get_r2(B_est / sqrt(n_train)))
