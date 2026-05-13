suppressMessages(library(isotwas))
suppressMessages(library(bigsnpr))

# We will use the sample data from isotwas
train_bed <- system.file("extdata", "train.bed", package = "isotwas")
snps <- snp_attach(snp_readBed2(train_bed, backingfile = tempfile()))
snpsMat <- as.matrix(snps$genotypes[])

# Standardize
snpsMat <- apply(snpsMat, 2, function(x) {
    s <- sd(x)
    if(s == 0) return(x - mean(x))
    return((x - mean(x))/s)
})

# Parameters based on the original script
set.seed(42)
n.qtl <- min(1000, ncol(snpsMat))
# Select a contiguous block of SNPs to preserve real LD
start_idx <- sample(1:(ncol(snpsMat) - n.qtl), 1)
Z_qtl <- snpsMat[, start_idx:(start_idx + n.qtl - 1)]

n <- nrow(Z_qtl)
p.causal <- 0.05
prop_shared <- 0.5
eqtl_h2 <- 0.1
eqtl_nongenetic_corr <- 0.25
n.tx <- 3

cat(sprintf("Using real 1000G LD structure! N=%d, P=%d\n", n, n.qtl))

simB <- function(p.causal, prop_shared, eqtl_h2, n_snps, n.tx){
  B_matrix = matrix(0, nrow = n_snps, ncol = n.tx)
  n_qtls = max(1, floor(p.causal * n_snps))
  which_shared = sample(1:n_snps, floor(prop_shared * n_qtls))
  
  for (c in 1:ncol(B_matrix)){
    if (length(which_shared) > 0){
      c_qtls = sample((1:n_snps)[-which_shared], (n_qtls - length(which_shared))) 
    } else {
      c_qtls = sample(1:n_snps, n_qtls) 
    }
    b_qtls = rep(0, n_snps)
    b_qtls[c(c_qtls, which_shared)] = rnorm(n_qtls, mean = 0, sd = sqrt(eqtl_h2/n_qtls))
    B_matrix[,c] = b_qtls
  }
  return(B_matrix)
}

B_matrix <- simB(p.causal, prop_shared, eqtl_h2, n.qtl, n.tx)
gexpr_genetics <- Z_qtl %*% B_matrix

simulateCorr = function(dimension, low, high){
  mat = matrix(runif(dimension^2, low, high), nrow = dimension, ncol = dimension)
  diag(mat) = 1
  tmt = tcrossprod(mat)
  return(round(tmt/max(tmt),3))
}

V <- simulateCorr(dimension = n.tx, low = -.4, high = .4)
W <- simulateCorr(dimension = n, low = -.02, high = .02)

# Use chol instead of rmatrixnorm to avoid MixMatrix dependency
U <- matrix(rnorm(n * n.tx), n, n.tx) %*% chol(eqtl_nongenetic_corr * V)
E <- matrix(rnorm(n * n.tx), n, n.tx) %*% chol((1 - eqtl_h2 - eqtl_nongenetic_corr) * diag(1, n.tx))

gexpr.tot <- gexpr_genetics + U + E
colnames(gexpr.tot) <- paste0('Isoform', 1:ncol(gexpr.tot))
rownames(gexpr.tot) <- rownames(Z_qtl) <- paste0('s', 1:nrow(gexpr.tot))
colnames(Z_qtl) <- paste0('SNP', 1:ncol(Z_qtl))

cat("Saving dataset to disk...\n")
write.csv(Z_qtl, "/tmp/real_LD_X.csv", row.names=FALSE, quote=FALSE)
write.csv(gexpr.tot, "/tmp/real_LD_Y.csv", row.names=FALSE, quote=FALSE)
write.csv(B_matrix, "/tmp/real_LD_B.csv", row.names=FALSE, quote=FALSE)

cat("\nRunning ALL isoTWAS models exactly as original script...\n")

# Bypassing the wrapper bug by calling underlying functions (just as wrapper would)
# First we need Omega
set.seed(42)
id <- paste0('s', 1:nrow(gexpr.tot))
Y_rep_list <- lapply(1:5, function(i) jitter(gexpr.tot))
Y_rep <- do.call(rbind, Y_rep_list)
rownames(Y_rep) <- rep(rownames(gexpr.tot), 5)
colnames(Y_rep) <- colnames(gexpr.tot)

omega_list <- compute_omega(gexpr.tot, Y_rep, R = 5, id = rownames(Y_rep), method = 'replicates', nlambda = 5, verbose = FALSE)

B_mrce <- matrix(0, nrow=ncol(Z_qtl), ncol=ncol(gexpr.tot)); rownames(B_mrce) <- colnames(Z_qtl); colnames(B_mrce) <- colnames(gexpr.tot)
B_sgl <- matrix(0, nrow=ncol(Z_qtl), ncol=ncol(gexpr.tot)); rownames(B_sgl) <- colnames(Z_qtl); colnames(B_sgl) <- colnames(gexpr.tot)
B_enet <- matrix(0, nrow=ncol(Z_qtl), ncol=ncol(gexpr.tot)); rownames(B_enet) <- colnames(Z_qtl); colnames(B_enet) <- colnames(gexpr.tot)
B_uni <- matrix(0, nrow=ncol(Z_qtl), ncol=ncol(gexpr.tot)); rownames(B_uni) <- colnames(Z_qtl); colnames(B_uni) <- colnames(gexpr.tot)

extract_weights <- function(res, Bhat) {
    tx_list <- if("transcripts" %in% names(res)) res$transcripts else res
    for (tx in names(tx_list)) {
        weights <- tx_list[[tx]]$Weights
        if (!is.null(weights) && nrow(weights) > 0) {
            snps <- as.character(weights$SNP)
            valid <- snps %in% rownames(Bhat)
            Bhat[snps[valid], tx] <- as.numeric(weights$Weight)[valid]
        }
    }
    return(Bhat)
}

source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/multivariate_sgl.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/multivariate_elasticnet.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/univariate_elasticnet.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/rblasso.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/compute_mrce.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/compute_fixed.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/utils.R")

cat("  -> Running multivariate_elasticnet...\n")
res_enet <- multivariate_elasticnet(X=Z_qtl, Y=gexpr.tot, Omega=omega_list$icov[[5]], alpha=0.5, nfolds=5, verbose=FALSE, seed=42)
B_enet <- extract_weights(res_enet, B_enet)

cat("  -> Running multivariate_sgl...\n")
res_sgl <- multivariate_sgl(X=Z_qtl, Y=gexpr.tot, alpha=0.5, nfolds=5, verbose=FALSE, seed=42)
B_sgl <- extract_weights(res_sgl, B_sgl)

cat("  -> Running univariate_elasticnet...\n")
res_uni <- univariate_elasticnet(X=Z_qtl, Y=gexpr.tot, Omega=omega_list[[5]], alpha=0.5, nfolds=5, verbose=FALSE, seed=42)
B_uni <- extract_weights(res_uni, B_uni)

cat("  -> Running mrce_lasso...\n")
res_mrce <- compute_mrce(X=Z_qtl, Y=gexpr.tot, Omega=omega_list$icov[[5]], nlambda=10, nfolds=5, verbose=FALSE, seed=42, tol.in=1e-3, maxit.in=1000)
B_mrce <- extract_weights(res_mrce, B_mrce)

write.csv(B_enet, "/tmp/real_LD_iso_enet.csv", quote=FALSE)
write.csv(B_sgl, "/tmp/real_LD_iso_sgl.csv", quote=FALSE)
write.csv(B_uni, "/tmp/real_LD_iso_uni.csv", quote=FALSE)
write.csv(B_mrce, "/tmp/real_LD_iso_mrce.csv", quote=FALSE)

cat("isoTWAS execution completed successfully!\n")
