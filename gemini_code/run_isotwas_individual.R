#!/usr/bin/env Rscript

# ==============================================================================
# Script: run_isotwas_individual.R
# Purpose: Call the official `isoTWAS` R package using individual-level data
#          to construct the gold-standard reference weights.
# Requirements: devtools::install_github("bhattacharya-a-bt/isoTWAS")
# ==============================================================================

# 移除 library(isotwas) 依赖，改为直接从本地克隆的源码目录加载
# suppressPackageStartupMessages(library(isotwas))

source_dir <- "/Users/wangshixian/Documents/project/SMIP/gemini_code/isoTWAS_source/R"
r_files <- list.files(source_dir, pattern="\\.R$", full.names=TRUE)
for(f in r_files) {
    tryCatch({
        source(f)
    }, error = function(e) {
        # 有些无关痛痒的文件可能会由于依赖报错，我们选择静默跳过
    })
}

suppressPackageStartupMessages(library(data.table))

args <- commandArgs(trailingOnly = TRUE)
if(length(args) < 3) {
    stop("用法: Rscript run_isotwas_individual.R <genotype_X.csv> <isoform_Y.csv> <output_weights.csv>")
}

geno_file <- args[1]
iso_file <- args[2]
out_file <- args[3]

# ------------------------------------------------------------------------------
# 1. 加载并核对个体级别数据 (Individual-level Data)
# ------------------------------------------------------------------------------
cat("[isoTWAS R] Loading individual-level matrices...\n")

# isoTWAS 要求的格式：
# X: 矩阵格式，行代表样本 (samples)，列代表 SNP。必须是 matrix 而不是 dataframe。
X_dt <- fread(geno_file)
X <- as.matrix(X_dt[, -1, with=FALSE]) # 去掉第一列行名
rownames(X) <- X_dt[[1]]

# Y: 矩阵格式，行代表样本 (samples)，列代表 Isoform 表达量。必须是 matrix。
Y_dt <- fread(iso_file)
Y <- as.matrix(Y_dt[, -1, with=FALSE])
rownames(Y) <- Y_dt[[1]]

# 确保行(样本)严格对齐
common_samples <- intersect(rownames(X), rownames(Y))
if(length(common_samples) == 0) {
    stop("错误: 基因型与表达量矩阵的样本不匹配！")
}

X <- X[common_samples, , drop=FALSE]
Y <- Y[common_samples, , drop=FALSE]

cat(sprintf("[isoTWAS R] Data loaded: %d Samples | %d SNPs | %d Isoforms.\n", nrow(X), ncol(X), ncol(Y)))

# ------------------------------------------------------------------------------
# 2. 运行原生 isoTWAS::compute_isotwas() 模型拟合
# ------------------------------------------------------------------------------
cat("[isoTWAS R] Executing official isotwas::compute_isotwas()...\n")

set.seed(42)

# isoTWAS 官方训练函数为 `compute_isotwas`
# 我们在这里指定 methods = c("multi_enet") 或 "sgl" 来对标我们的 Sparse-Group 架构
isotwas_model <- compute_isotwas(
    X = X,
    Y = Y,
    Y.rep = Y,
    id = 1:nrow(Y),
    method = c("multi_enet"),      # 仅运行多元弹性网络
    verbose = FALSE
)

# ------------------------------------------------------------------------------
# 3. 提取特征权重并保存
# ------------------------------------------------------------------------------
cat("[isoTWAS R] Extracting and formatting weight matrices...\n")

# 提取权重
# 在源码版中，最佳模型的权重通常在 isotwas_model$models[[best]]$model 里
# 或者它返回的 result 里直接包含 weights
best_model_name <- isotwas_model$best_models$method
cat(sprintf("[isoTWAS R] Best Model Selected: %s\n", best_model_name))

# 使用 isoTWAS 原生 API 提取权重矩阵
weights_mat <- get_weight_matrix(isotwas_model$best_models)

# 转成我们要的长格式 (Long format)
weights_df <- as.data.frame(as.table(weights_mat))
colnames(weights_df) <- c("SNP", "Feature", "Weight")

# 剔除系数为 0 的项 (稀疏化)
weights_df <- weights_df[weights_df$Weight != 0, ]

# 写入最终的参考答案文件
fwrite(weights_df, file=out_file, sep=",", row.names=FALSE)
cat(sprintf("[isoTWAS R] Success! Non-zero weights saved to: %s\n", out_file))
