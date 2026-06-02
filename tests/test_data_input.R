# tests/test_data_input.R
# 集成测试：plain Rscript + stopifnot + PASS
# 依赖真实 Mayo 数据——需要磁盘路径可访问

.find_root <- function() {
  d <- normalizePath(getwd())
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d)
    d <- dirname(d)
  d
}
ROOT <- .find_root()
source(file.path(ROOT, "R", "data_input.R"))

MAYO   <- "/Users/wangshixian/Documents/project/SMIP/data/mayo"
LD_DIR <- "/Volumes/WSX19819083255_data/data_genomic/LD_1000G_EUR/ctwas_LD"
GENE   <- "ENSG00000093072"
N      <- 300L

QTL_FILE  <- file.path(MAYO, "task2_MAYO-TCX-ADPAPSP_results.txt")
SNP_POS   <- file.path(MAYO, "11_snp_positions_final_data.txt")
GIM_FILE  <- file.path(MAYO, "gene_isoform_map.txt")
EXPR_FILE <- file.path(MAYO, "task2_expression_data.txt")

# ── Task 2: load_qtl_for_gene ─────────────────────────────────────────────────
cat("Task 2: load_qtl_for_gene ... ")
qtl_df <- load_qtl_for_gene(QTL_FILE, GENE, gene_isoform_map = GIM_FILE)
stopifnot(is.data.frame(qtl_df))
stopifnot(all(c("snp", "isoform", "beta") %in% names(qtl_df)))
stopifnot(length(unique(qtl_df$isoform)) == 2L)
stopifnot(all(c("ENST00000330232", "ENST00000469063") %in% unique(qtl_df$isoform)))
stopifnot(length(unique(qtl_df$snp)) == 521L)
stopifnot(is.numeric(qtl_df$beta))
cat("PASS\n")

# ── Task 3: bridge_snp_ids ────────────────────────────────────────────────────
cat("Task 3: bridge_snp_ids ... ")
qtl_snps <- unique(qtl_df$snp)
rvar_file <- file.path(LD_DIR, "1000G_b38_0.1_chr22.R_snp.15927607_17193405.Rvar")
sm <- bridge_snp_ids(qtl_snps, SNP_POS, rvar_file)
stopifnot(is.data.frame(sm))
stopifnot(all(c("rsid", "rvar_row_idx") %in% names(sm)))
stopifnot(all(sm$rvar_row_idx >= 1L))
stopifnot(all(sm$rvar_row_idx <= 7327L))
stopifnot(all(sm$rsid %in% qtl_snps))
stopifnot(!anyDuplicated(sm$rsid))
stopifnot(!anyDuplicated(sm$rvar_row_idx))
stopifnot(nrow(sm) > 0L)
cat("PASS\n")

# ── Task 4: build_R ───────────────────────────────────────────────────────────
cat("Task 4: build_R ... ")
rds_file <- file.path(LD_DIR, "1000G_b38_0.1_chr22.R_snp.15927607_17193405.RDS")
R_mat <- build_R(rds_file, sm)
p <- nrow(sm)
stopifnot(is.matrix(R_mat))
stopifnot(dim(R_mat) == c(p, p))
stopifnot(identical(rownames(R_mat), sm$rsid))
stopifnot(identical(colnames(R_mat), sm$rsid))
stopifnot(all(abs(diag(R_mat) - 1) < 1e-10))
stopifnot(max(abs(R_mat - t(R_mat))) < 1e-10)
stopifnot(min(R_mat) >= -1 - 1e-10, max(R_mat) <= 1 + 1e-10)
cat("PASS\n")

# ── Task 5: build_C ───────────────────────────────────────────────────────────
cat("Task 5: build_C ... ")
isoform_ids <- c("ENST00000330232", "ENST00000469063")
C_mat <- build_C(qtl_df, sm$rsid, isoform_ids)
p <- length(sm$rsid); K <- length(isoform_ids)
stopifnot(is.matrix(C_mat))
stopifnot(dim(C_mat) == c(p, K))
stopifnot(identical(rownames(C_mat), sm$rsid))
stopifnot(identical(colnames(C_mat), isoform_ids))
stopifnot(is.numeric(C_mat))
stopifnot(sum(abs(C_mat) > 1e-12) > 0L)
stopifnot(all(is.finite(C_mat)))
cat("PASS\n")

# ── Task 6: build_S ───────────────────────────────────────────────────────────
cat("Task 6: build_S (provided) ... ")
K <- length(isoform_ids)
S_mat <- build_S(EXPR_FILE, GIM_FILE, GENE, isoform_ids)
stopifnot(is.matrix(S_mat))
stopifnot(dim(S_mat) == c(K, K))
stopifnot(identical(rownames(S_mat), isoform_ids))
stopifnot(identical(colnames(S_mat), isoform_ids))
stopifnot(all(abs(diag(S_mat) - 1) < 0.05))
stopifnot(max(abs(S_mat - t(S_mat))) < 1e-10)
cat("PASS\n")

cat("Task 6: build_S (NULL inputs → NULL) ... ")
S_null <- build_S(NULL, NULL, GENE, isoform_ids)
stopifnot(is.null(S_null))
cat("PASS\n")

# ── Task 7: make_summary_stats ────────────────────────────────────────────────
cat("Task 7: make_summary_stats (with S) ... ")
ss <- make_summary_stats(
  gene_id          = GENE,
  qtl_file         = QTL_FILE,
  snp_pos_file     = SNP_POS,
  ld_dir           = LD_DIR,
  n                = N,
  expr_file        = EXPR_FILE,
  gene_isoform_map = GIM_FILE
)
stopifnot(all(c("R","C","S","n","snp_ids","isoform_ids","n_snps","n_isoforms") %in% names(ss)))
p <- ss$n_snps; K <- ss$n_isoforms
stopifnot(dim(ss$R) == c(p, p))
stopifnot(dim(ss$C) == c(p, K))
stopifnot(dim(ss$S) == c(K, K))
stopifnot(ss$n == N)
stopifnot(all(abs(diag(ss$R) - 1) < 1e-10))
stopifnot(identical(ss$snp_ids, rownames(ss$R)))
stopifnot(K == 2L)
cat("PASS\n")

cat("Task 7: make_summary_stats (no S) ... ")
ss2 <- make_summary_stats(
  gene_id          = GENE,
  qtl_file         = QTL_FILE,
  snp_pos_file     = SNP_POS,
  ld_dir           = LD_DIR,
  n                = N,
  gene_isoform_map = GIM_FILE
)
stopifnot(is.null(ss2$S))
stopifnot(dim(ss2$R) == c(ss2$n_snps, ss2$n_snps))
cat("PASS\n")
