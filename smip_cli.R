#!/usr/bin/env Rscript
# smip_cli.R — SMIP CLI 入口
# 用法: Rscript smip_cli.R --gene ENSG... --qtl <file> --snp-pos <file>
#                          --ld-dir <dir> --n <int> --model sg_decoupled
#                          [--expr <file>] [--gene-isoform-map <file>]
#                          [--out <dir>] [--save-rcs]

suppressPackageStartupMessages(library(optparse))

option_list <- list(
  make_option("--gene",             type = "character", help = "Target gene ENSG ID"),
  make_option("--qtl",              type = "character", help = "matrixQTL result file"),
  make_option("--snp-pos",          type = "character", help = "SNP position file (snpid chr pos)"),
  make_option("--ld-dir",           type = "character", help = "Directory with .RDS + .Rvar LD files"),
  make_option("--n",                type = "integer",   help = "Sample size used in QTL analysis"),
  make_option("--model",            type = "character", default = "sg_decoupled",
              help = "Model: sg_decoupled | sg_explicit | unien | mvsusie | susie | mrce [default: sg_decoupled]"),
  make_option("--expr",             type = "character", default = NULL,
              help = "(Optional) isoform expression matrix for computing S"),
  make_option("--gene-isoform-map", type = "character", default = NULL,
              help = "(Optional) gene-isoform mapping file (required when --gene is ENSG ID)"),
  make_option("--out",              type = "character", default = "smip_output",
              help = "Output directory [default: smip_output]"),
  make_option("--save-rcs",         action = "store_true", default = FALSE,
              help = "Also save R/C/S as {gene}_rcs.rds in output dir")
)

opt <- parse_args(OptionParser(option_list = option_list))

# 必填参数检查
required <- c("gene", "qtl", "snp-pos", "ld-dir", "n")
missing  <- required[!required %in% names(opt) | vapply(required, function(x) is.null(opt[[x]]), logical(1))]
if (length(missing) > 0L)
  stop(sprintf("Missing required arguments: %s", paste0("--", missing, collapse = ", ")))

# MRCE 需要 S
if (opt$model == "mrce" && is.null(opt$expr))
  stop("--model mrce requires --expr (expression file for computing S)")

# Source smipR（cwd-robust）
.cli_root <- local({
  ca <- commandArgs(FALSE)
  m  <- grep("^--file=", ca, value = TRUE)
  if (length(m)) normalizePath(dirname(sub("^--file=", "", m[1])), mustWork = FALSE)
  else normalizePath(getwd(), mustWork = FALSE)
})
source(file.path(.cli_root, "smipR.R"))
source(file.path(.cli_root, "R", "data_input.R"))

# ── 构建 summary statistics ───────────────────────────────────────────────────
message(sprintf("[smip] gene=%s  model=%s  n=%d", opt$gene, opt$model, opt$n))
ss <- make_summary_stats(
  gene_id          = opt$gene,
  qtl_file         = opt$qtl,
  snp_pos_file     = opt[["snp-pos"]],
  ld_dir           = opt[["ld-dir"]],
  n                = opt$n,
  expr_file        = opt$expr,
  gene_isoform_map = opt[["gene-isoform-map"]]
)
message(sprintf("[smip] p=%d  K=%d  S=%s",
                ss$n_snps, ss$n_isoforms,
                if (is.null(ss$S)) "NULL (Omega=I)" else "computed"))

# ── 运行模型 ──────────────────────────────────────────────────────────────────
B <- switch(opt$model,
  sg_decoupled = {
    res <- ebic_grid_search_sg_decoupled(ss$R, ss$C, ss$S, ss$n)
    res$B
  },
  sg_explicit = {
    res <- ebic_grid_search_sg_explicit(ss$R, ss$C, ss$S, ss$n)
    res$B
  },
  unien = {
    res <- ebic_grid_search_univariate(ss$R, ss$C, ss$n)
    res$B
  },
  mvsusie = {
    res <- fit_mvsusie(ss$R, ss$C, ss$S, ss$n)
    res$B
  },
  susie = {
    res <- fit_susie(ss$R, ss$C, ss$S, ss$n)
    res$B
  },
  mrce = {
    res <- fit_mrce(ss$R, ss$C, ss$S, ss$n)
    res$B
  },
  stop(sprintf("Unknown model '%s'. Choose: sg_decoupled, sg_explicit, unien, mvsusie, susie, mrce", opt$model))
)

rownames(B) <- ss$snp_ids
colnames(B) <- ss$isoform_ids

# ── 写出结果 ──────────────────────────────────────────────────────────────────
dir.create(opt$out, showWarnings = FALSE, recursive = TRUE)

b_path <- file.path(opt$out, paste0(opt$gene, "_B.tsv"))
write.table(B, b_path, sep = "\t", quote = FALSE, col.names = NA)
message(sprintf("[smip] B matrix written → %s", b_path))

nz <- sum(apply(abs(B) > 1e-10, 1, any))
summ <- data.frame(
  gene           = opt$gene,
  model          = opt$model,
  n_snps         = ss$n_snps,
  n_isoforms     = ss$n_isoforms,
  n_nonzero_snps = nz,
  S_used         = !is.null(ss$S)
)
s_path <- file.path(opt$out, paste0(opt$gene, "_summary.tsv"))
write.table(summ, s_path, sep = "\t", quote = FALSE, row.names = FALSE)
message(sprintf("[smip] summary written → %s", s_path))

if (opt[["save-rcs"]]) {
  rcs_path <- file.path(opt$out, paste0(opt$gene, "_rcs.rds"))
  saveRDS(list(R = ss$R, C = ss$C, S = ss$S, n = ss$n), rcs_path)
  message(sprintf("[smip] R/C/S saved → %s", rcs_path))
}

message("[smip] done.")
