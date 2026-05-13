suppressMessages(library(isotwas))
suppressMessages(library(data.table))

# Source local files to avoid missing functions from outdated installed package
# Source all local files to avoid missing functions from outdated installed package
r_files <- list.files("/Users/wangshixian/Documents/project/SMIP/isotwas/R", pattern="\\.R$", full.names=TRUE)
for (f in r_files) {
    if (!grepl("isotwas-package.R", f)) {
        source(f)
    }
}

args <- commandArgs(trailingOnly = TRUE)
X_file <- args[1]
Y_file <- args[2]
out_file <- args[3]

X <- as.matrix(fread(X_file, data.table=FALSE, header=TRUE))
Y <- as.matrix(fread(Y_file, data.table=FALSE, header=TRUE))
X <- scale(X)
Y <- scale(Y)
rownames(X) <- paste0("S_", 1:nrow(X))
rownames(Y) <- paste0("S_", 1:nrow(Y))


tx_names <- colnames(Y)

# Generate Y.rep
set.seed(42)
Y_rep_list <- lapply(1:5, function(i) jitter(Y))
Y_rep <- do.call(rbind, Y_rep_list)
rownames(Y_rep) <- rep(rownames(Y), 5)
colnames(Y_rep) <- colnames(Y)

cat("Computing Omega...\n")
omega_list <- compute_omega(Y, Y_rep, R = 5, id = rownames(Y_rep), method = 'replicates', nlambda = 5, verbose = FALSE)

# We will collect B_hats from different models
B_mrce <- matrix(0, nrow=ncol(X), ncol=ncol(Y)); rownames(B_mrce) <- colnames(X); colnames(B_mrce) <- colnames(Y)
B_sgl <- matrix(0, nrow=ncol(X), ncol=ncol(Y)); rownames(B_sgl) <- colnames(X); colnames(B_sgl) <- colnames(Y)
B_enet <- matrix(0, nrow=ncol(X), ncol=ncol(Y)); rownames(B_enet) <- colnames(X); colnames(B_enet) <- colnames(Y)
B_uni <- matrix(0, nrow=ncol(X), ncol=ncol(Y)); rownames(B_uni) <- colnames(X); colnames(B_uni) <- colnames(Y)

extract_weights <- function(res, Bhat) {
    if ("transcripts" %in% names(res)) {
        tx_list <- res$transcripts
    } else {
        tx_list <- res
    }
    
    for (tx in names(tx_list)) {
        weights <- tx_list[[tx]]$Weights
        if (!is.null(weights) && nrow(weights) > 0) {
            snps <- as.character(weights$SNP)
            vals <- as.numeric(weights$Weight)
            valid <- snps %in% rownames(Bhat)
            cat(sprintf("Model found %d weights for %s\n", length(vals), tx))
            Bhat[snps[valid], tx] <- vals[valid]
        } else {
            cat(sprintf("Model found 0 weights for %s\n", tx))
        }
    }
    return(Bhat)
}

cat("Running mrce_lasso...\n")
res_mrce <- compute_mrce(X=X, Y=Y, Omega=omega_list$icov[[5]], nlambda=10, nfolds=5, verbose=FALSE, seed=42, tol.in=1e-3, maxit.in=1000)
B_mrce <- extract_weights(res_mrce, B_mrce)

cat("Running multivariate_sgl...\n")
res_sgl <- multivariate_sgl(X=X, Y=Y, alpha=0.5, nfolds=5, verbose=FALSE, seed=42)
B_sgl <- extract_weights(res_sgl, B_sgl)

cat("Running multivariate_elasticnet...\n")
res_enet <- multivariate_elasticnet(X=X, Y=Y, Omega=omega_list$icov[[5]], alpha=0.5, nfolds=5, verbose=FALSE, seed=42)
B_enet <- extract_weights(res_enet, B_enet)

cat("Running univariate_elasticnet...\n")
res_uni <- univariate_elasticnet(X=X, Y=Y, Omega=omega_list[[5]], alpha=0.5, nfolds=5, verbose=FALSE, seed=42)
B_uni <- extract_weights(res_uni, B_uni)

# Save to a single csv (flattened or multi-column)
# For simplicity, we just save them side by side
# But python needs to read them. Let's save as an RData or multiple CSVs.
write.csv(B_mrce, file=paste0(out_file, "_mrce.csv"), quote=FALSE)
write.csv(B_sgl, file=paste0(out_file, "_sgl.csv"), quote=FALSE)
write.csv(B_enet, file=paste0(out_file, "_enet.csv"), quote=FALSE)
write.csv(B_uni, file=paste0(out_file, "_uni.csv"), quote=FALSE)
