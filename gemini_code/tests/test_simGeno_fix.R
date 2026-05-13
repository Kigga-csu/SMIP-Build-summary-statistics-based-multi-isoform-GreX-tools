require(MOSTWAS)
require(data.table)

cat("Loading Mayo genotype...\n")
mayo_df <- fread("/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt", data.table=FALSE, sep="\t", nrows=500)
snp_ids <- mayo_df[, 1]
mayo_df <- mayo_df[, -1]

# Convert to numeric explicitly
mayo_df_num <- apply(mayo_df, 2, as.numeric)

# Impute missing values with row means
for(i in 1:nrow(mayo_df_num)) {
    na_idx <- is.na(mayo_df_num[i,])
    if(any(na_idx)) {
        mayo_df_num[i, na_idx] <- mean(mayo_df_num[i,], na.rm=TRUE)
    }
}

# Remove zero variance SNPs
vars <- apply(mayo_df_num, 1, var)
keep <- vars > 0
mayo_df_num <- mayo_df_num[keep, ]
snp_ids <- snp_ids[keep]
cat("Kept", sum(keep), "SNPs with variance > 0\n")

# simGeno expects the first column to be dropped, so we put snp_ids as the first column.
geno_input <- cbind(SNP=snp_ids, as.data.frame(mayo_df_num))

n.qtl <- 1000
cat("Running simGeno...\n")
Z_qtl <- tryCatch({
    simGeno(geno_input, n.qtl)
}, error=function(e) {
    cat("Error:", conditionMessage(e), "\n")
    NULL
})

if(!is.null(Z_qtl)) {
    cat("Success! Generated Z_qtl shape:", dim(Z_qtl)[1], "x", dim(Z_qtl)[2], "\n")
}
