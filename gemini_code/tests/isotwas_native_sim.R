suppressMessages(library(isotwas))
suppressMessages(library(MASS))

set.seed(42)

# One specific parameter configuration
n <- 500
n.qtl <- 1000
p.causal <- 0.01
prop_shared <- 0.5
eqtl_h2 <- 0.1
eqtl_nongenetic_corr <- 0.1
n.tx <- 3

# Simulate genetics (independent for simplicity, or AR1)
Z_qtl <- matrix(rnorm(n * n.qtl), nrow = n, ncol = n.qtl)
Z_qtl <- scale(Z_qtl)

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

U <- matrix(rnorm(n * n.tx), n, n.tx) %*% chol(eqtl_nongenetic_corr * V)
E <- matrix(rnorm(n * n.tx), n, n.tx) %*% chol((1 - eqtl_h2 - eqtl_nongenetic_corr) * diag(1, n.tx))

gexpr.tot <- gexpr_genetics + U + E
colnames(gexpr.tot) <- paste0('Isoform', 1:ncol(gexpr.tot))
rownames(gexpr.tot) <- rownames(Z_qtl) <- paste0('s', 1:nrow(gexpr.tot))
colnames(Z_qtl) <- paste0('SNP', 1:ncol(Z_qtl))
id <- paste0('s', 1:nrow(gexpr.tot))
gene_expression <- rowSums(gexpr.tot)

cat("Running compute_isotwas with identical settings to their simulation...\n")
model = compute_isotwas(X = Z_qtl,
                        Y = gexpr.tot,
                        Y.rep = gexpr.tot,
                        R = 1,
                        id = as.factor(id),
                        omega_est = 'mean',
                        omega_nlambda = 5,
                        method = c('multi_enet', 'mrce_lasso', 'univariate'),
                        predict_nlambda = 5,
                        family = 'gaussian',
                        scale = FALSE,
                        alpha = 0.5,
                        nfolds = 5,
                        verbose = TRUE,
                        par = FALSE,
                        n.cores = 1,
                        tx_names = colnames(gexpr.tot),
                        seed = 42,
                        run_all = FALSE,
                        return_all = TRUE,
                        tol.in = 1e-3,
                        maxit.in = 1e3)

print("isoTWAS Model Summary:")
print(model$comparison)
