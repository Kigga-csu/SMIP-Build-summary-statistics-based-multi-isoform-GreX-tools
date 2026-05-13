require(isotwas)
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/compute_isotwas.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/isotwas_model.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/multivariate_elasticnet.R")
source("/Users/wangshixian/Documents/project/SMIP/isotwas/R/utils.R")

args <- commandArgs(trailingOnly=TRUE)
X_file <- args[1]
Y_file <- args[2]
out_file <- args[3]

X <- as.matrix(read.csv(X_file, row.names=1))
Y <- as.matrix(read.csv(Y_file, row.names=1))

# Scale X and Y
X <- scale(X)
Y <- scale(Y)

id <- paste0('s', 1:nrow(X))

cat("Running compute_isotwas...\n")
model <- compute_isotwas(X = X,
                        Y = Y,
                        Y.rep = Y,
                        R = 1,
                        id = as.factor(id),
                        omega_est = 'mean',
                        omega_nlambda = 5,
                        method = c('multi_enet'),
                        predict_nlambda = 5,
                        family = 'gaussian',
                        scale = F,
                        alpha = 0.5,
                        nfolds = 5,
                        verbose = F,
                        par = F,
                        tx_names = colnames(Y),
                        seed = 42,
                        run_all = F,
                        return_all = F)

# Extract B matrix from best model
Bhat <- matrix(0, nrow=ncol(X), ncol=ncol(Y))
rownames(Bhat) <- colnames(X)
colnames(Bhat) <- colnames(Y)

tx_models <- model$best_models$transcripts

for (tx_name in names(tx_models)) {
    weights <- tx_models[[tx_name]]$weights
    if (nrow(weights) > 0) {
        snps <- as.character(weights$SNP)
        vals <- as.numeric(weights$Weight)
        valid_snps <- snps[snps %in% rownames(Bhat)]
        valid_vals <- vals[snps %in% rownames(Bhat)]
        Bhat[valid_snps, tx_name] <- valid_vals
    }
}

write.csv(Bhat, file=out_file, row.names=TRUE, quote=FALSE)
cat("compute_isotwas finished and saved to", out_file, "\n")
