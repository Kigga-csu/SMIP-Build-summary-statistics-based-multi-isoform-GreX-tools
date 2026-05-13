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
Omega <- MASS::ginv(cor(Y))

# Source necessary files from isoTWAS source
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/multivariate_elasticnet.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/utils.R")
if(file.exists("/Users/wangshixian/Documents/project/SMIP/isotwas/R/isotwas_model.R")) {
    source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/isotwas_model.R")
}
if(file.exists("/Users/wangshixian/Documents/project/SMIP/isotwas/R/classes.R")) {
    source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/classes.R")
}
if(file.exists("/Users/wangshixian/Documents/project/SMIP/isotwas/R/models.R")) {
    source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/models.R")
}

# Ensure tx_names exist
if (is.null(colnames(Y))) colnames(Y) <- paste0("V", 1:ncol(Y))
if (is.null(colnames(X))) colnames(X) <- paste0("V", 1:ncol(X))

res <- multivariate_elasticnet(X = X, Y = Y, Omega = Omega, scale = FALSE, 
                               nfolds = 5, verbose = FALSE, par = FALSE, 
                               seed = 42)

# Extract B matrix
q <- ncol(Y)
p <- ncol(X)
Bhat <- matrix(0, nrow=p, ncol=q)
rownames(Bhat) <- colnames(X)
colnames(Bhat) <- colnames(Y)

for (tx in names(res$transcripts)) {
    tx_model <- res$transcripts[[tx]]
    weights <- tx_model$weights
    if (nrow(weights) > 0) {
        snps <- as.character(weights$SNP)
        vals <- as.numeric(weights$Weight)
        valid_snps <- snps[snps %in% rownames(Bhat)]
        valid_vals <- vals[snps %in% rownames(Bhat)]
        Bhat[valid_snps, tx] <- valid_vals
    }
}

write.csv(Bhat, file=out_file, row.names=TRUE, quote=FALSE)
