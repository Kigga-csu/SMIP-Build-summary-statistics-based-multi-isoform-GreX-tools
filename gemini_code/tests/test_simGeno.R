require(MOSTWAS)
require(data.table)

cat("Loading Mayo genotype...\n")
mayo_df <- fread("/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt", data.table=FALSE, sep="\t", nrows=500)
# Rows are SNPs, columns are samples in this CSV
rownames(mayo_df) <- mayo_df[, 1]
mayo_df <- mayo_df[, -1]

# Check shape
cat("Mayo genotype shape (SNPs x Samples):", dim(mayo_df)[1], "x", dim(mayo_df)[2], "\n")

# Impute missing values with row means (if any)
for(i in 1:nrow(mayo_df)) {
    mayo_df[i, is.na(mayo_df[i,])] <- mean(mayo_df[i,], na.rm=TRUE)
}

# The simGeno function expects SNPs as rows and samples as columns, according to t() usage.
# Let's test simGeno
n.qtl <- 500
cat("Running simGeno...\n")
Z_qtl <- tryCatch({
    simGeno(as.matrix(mayo_df), n.qtl)
}, error=function(e) {
    cat("Error with SNPs x Samples:", conditionMessage(e), "\n")
    NULL
})

if(is.null(Z_qtl)) {
    cat("Trying transposed (Samples x SNPs)...\n")
    Z_qtl <- simGeno(t(as.matrix(mayo_df)), n.qtl)
}

cat("Generated Z_qtl shape:", dim(Z_qtl)[1], "x", dim(Z_qtl)[2], "\n")
head(Z_qtl[, 1:5])
