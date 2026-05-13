require(MOSTWAS)
require(data.table)
require(MixMatrix)
require(mvnfast)

generate_simulation <- function(n_train, n_test, p, n_tx, p_causal, prop_shared, eqtl_h2, eqtl_nongenetic_corr, out_dir) {
    # Load Mayo data
    mayo_df <- fread("/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt", data.table=FALSE, sep="\t", nrows=p)
    snp_ids <- mayo_df[, 1]
    mayo_df <- mayo_df[, -1]
    
    mayo_df_num <- apply(mayo_df, 2, as.numeric)
    for(i in 1:nrow(mayo_df_num)) {
        na_idx <- is.na(mayo_df_num[i,])
        if(any(na_idx)) {
            mayo_df_num[i, na_idx] <- mean(mayo_df_num[i,], na.rm=TRUE)
        }
    }
    vars <- apply(mayo_df_num, 1, var)
    keep <- vars > 0
    mayo_df_num <- mayo_df_num[keep, ]
    snp_ids <- snp_ids[keep]
    p_actual <- sum(keep)
    
    geno_input <- cbind(SNP=snp_ids, as.data.frame(mayo_df_num))
    
    n_total <- n_train + n_test
    
    # 1. Simulate Genotypes
    Z_qtl <- simGeno(geno_input, n_total)
    colnames(Z_qtl) <- snp_ids
    rownames(Z_qtl) <- paste0("Sample", 1:n_total)
    
    # 2. Simulate B matrix
    n_qtls <- max(1, floor(p_causal * p_actual))
    which_shared <- sample(1:p_actual, floor(prop_shared * n_qtls))
    
    B_matrix <- matrix(0, nrow=p_actual, ncol=n_tx)
    rownames(B_matrix) <- snp_ids
    colnames(B_matrix) <- paste0("Isoform", 1:n_tx)
    
    for(c in 1:n_tx) {
        if(length(which_shared) > 0) {
            c_qtls <- sample((1:p_actual)[-which_shared], n_qtls - length(which_shared))
        } else {
            c_qtls <- sample(1:p_actual, n_qtls)
        }
        b_qtls <- rep(0, p_actual)
        
        b_qtls[c(c_qtls, which_shared)] <- rnorm(n_qtls, mean=0, sd=sqrt(eqtl_h2/n_qtls))
        B_matrix[, c] <- b_qtls
    }
    
    # 3. Simulate Gene Expression
    gexpr_genetics <- Z_qtl %*% B_matrix
    
    simulateCorr <- function(dimension, low, high) {
        mat <- matrix(runif(dimension^2, low, high), nrow=dimension, ncol=dimension)
        diag(mat) <- 1
        tmt <- tcrossprod(mat)
        tmt <- tmt / max(tmt)
        # Force positive definite by adding to diagonal
        diag(tmt) <- diag(tmt) + 0.1
        # Re-normalize diagonal to 1
        D <- diag(1 / sqrt(diag(tmt)))
        tmt <- D %*% tmt %*% D
        return(tmt)
    }
    
    V <- simulateCorr(dimension=n_tx, low=-0.4, high=0.4)
    W <- simulateCorr(dimension=n_total, low=-0.02, high=0.02)
    U <- MixMatrix::rmatrixnorm(n=1, mean=matrix(0, ncol=n_tx, nrow=n_total), U=eqtl_nongenetic_corr*W, V=eqtl_nongenetic_corr*V)
    
    E <- t(mvnfast::rmvn(n=n_tx, mu=rep(0, n_total), sigma=(1 - eqtl_h2 - eqtl_nongenetic_corr)*diag(1, nrow=n_total)))
    
    gexpr_tot <- gexpr_genetics + U + E
    colnames(gexpr_tot) <- colnames(B_matrix)
    rownames(gexpr_tot) <- rownames(Z_qtl)
    
    # Write to files
    write.csv(Z_qtl, file.path(out_dir, "sim_X.csv"), row.names=FALSE)
    write.csv(gexpr_tot, file.path(out_dir, "sim_Y.csv"), row.names=FALSE)
    write.csv(B_matrix, file.path(out_dir, "sim_B.csv"), row.names=FALSE)
}

args <- commandArgs(trailingOnly=TRUE)
if(length(args) >= 9) {
    n_train <- as.numeric(args[1])
    n_test <- as.numeric(args[2])
    p <- as.numeric(args[3])
    n_tx <- as.numeric(args[4])
    p_causal <- as.numeric(args[5])
    prop_shared <- as.numeric(args[6])
    eqtl_h2 <- as.numeric(args[7])
    eqtl_nongenetic_corr <- as.numeric(args[8])
    out_dir <- args[9]
    generate_simulation(n_train, n_test, p, n_tx, p_causal, prop_shared, eqtl_h2, eqtl_nongenetic_corr, out_dir)
}
