suppressMessages(library(isotwas))
suppressMessages(library(data.table))

args <- commandArgs(trailingOnly = TRUE)
X_file <- args[1]
Y_file <- args[2]
out_file <- args[3]

X <- as.matrix(fread(X_file, data.table=FALSE, header=TRUE))
Y <- as.matrix(fread(Y_file, data.table=FALSE, header=TRUE))

# Standardize
X <- scale(X)
Y <- scale(Y)

# Estimate Omega (inverse covariance of Y)
# If q is small and N is large, solve(cor(Y)) works.
# For safety with pseudo-inverse if needed:
Omega <- MASS::ginv(cor(Y))

# Run MRCE
res <- compute_mrce(X = X, Y = Y, Omega = Omega, nlambda = 20, nfolds = 5,
                    tol.in = 1e-3, maxit.in = 1000, verbose = FALSE, seed = 42)

# Extract B matrix
q <- ncol(Y)
p <- ncol(X)
Bhat <- matrix(0, nrow=p, ncol=q)
rownames(Bhat) <- colnames(X)
colnames(Bhat) <- colnames(Y)

for (tx in names(res$transcripts)) {
    tx_model <- res$transcripts[[tx]]
    weights <- tx_model$Weights
    if (nrow(weights) > 0) {
        snps <- as.character(weights$SNP)
        vals <- as.numeric(weights$Weight)
        valid_snps <- snps[snps %in% rownames(Bhat)]
        valid_vals <- vals[snps %in% rownames(Bhat)]
        Bhat[valid_snps, tx] <- valid_vals
    }
}

write.csv(Bhat, file=out_file, row.names=TRUE, quote=FALSE)
