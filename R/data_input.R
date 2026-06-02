# R/data_input.R — summary statistics → R, C, S
# 唯一公开接口：make_summary_stats()
# 内部函数以 . 开头，不导出

# ── 内部辅助 ──────────────────────────────────────────────────────────────────

.load_snp_pos <- function(snp_pos_file, snp_ids) {
  pos <- data.table::fread(snp_pos_file, data.table = FALSE,
                           col.names = c("snpid", "chr", "pos"))
  pos[pos$snpid %in% snp_ids, , drop = FALSE]
}

.load_rvar <- function(rvar_file) {
  rv <- data.table::fread(rvar_file, data.table = FALSE)
  rv$rvar_row_idx <- seq_len(nrow(rv))
  rv
}

.select_ld_block <- function(ld_dir, snp_pos_df) {
  rvar_files <- list.files(ld_dir, pattern = "\\.Rvar$", full.names = TRUE)
  if (length(rvar_files) == 0L)
    stop(sprintf("No .Rvar files found in ld_dir: %s", ld_dir))

  counts <- vapply(rvar_files, function(rf) {
    rv <- data.table::fread(rf, data.table = FALSE, select = c("chrom", "pos"))
    sum(paste(snp_pos_df$chr, snp_pos_df$pos) %in% paste(rv$chrom, rv$pos))
  }, integer(1))

  if (max(counts) == 0L)
    stop("No LD block in ld_dir covers any of the gene's SNPs.")

  rvar_files[which.max(counts)]
}

# ── 公开构建函数 ───────────────────────────────────────────────────────────────

load_qtl_for_gene <- function(qtl_file, gene_id, gene_isoform_map = NULL) {
  qtl <- data.table::fread(qtl_file, data.table = FALSE)
  names(qtl)[names(qtl) == "SNP"]  <- "snp"
  names(qtl)[names(qtl) == "gene"] <- "isoform"

  if (!is.null(gene_isoform_map)) {
    gim <- data.table::fread(gene_isoform_map, data.table = FALSE)
    ensts <- unique(gim$gene[gim$geneID == gene_id])
    if (length(ensts) == 0L)
      stop(sprintf("gene_id '%s' not found in gene_isoform_map", gene_id))
    qtl <- qtl[qtl$isoform %in% ensts, , drop = FALSE]
  } else {
    qtl <- qtl[qtl$isoform == gene_id, , drop = FALSE]
  }

  if (nrow(qtl) == 0L)
    stop(sprintf("No QTL rows found for gene '%s'", gene_id))

  qtl[, c("snp", "isoform", "beta")]
}

bridge_snp_ids <- function(qtl_snps, snp_pos_file, rvar_file) {
  sp <- .load_snp_pos(snp_pos_file, qtl_snps)
  rv <- .load_rvar(rvar_file)

  merged <- merge(
    sp,
    rv[, c("chrom", "pos", "rvar_row_idx")],
    by.x = c("chr", "pos"),
    by.y = c("chrom", "pos"),
    all = FALSE
  )

  if (nrow(merged) == 0L)
    stop("bridge_snp_ids: no SNPs matched between QTL and Rvar. Check chr/pos compatibility.")

  # deduplicate: if chr+pos maps to multiple rvar rows, keep first match
  merged <- merged[!duplicated(merged$snpid), , drop = FALSE]
  # also ensure rvar_row_idx is unique
  merged <- merged[!duplicated(merged$rvar_row_idx), , drop = FALSE]

  n_lost <- length(qtl_snps) - nrow(merged)
  if (n_lost > 0L)
    warning(sprintf("bridge_snp_ids: %d / %d QTL SNPs not found in Rvar — excluded from R and C.",
                    n_lost, length(qtl_snps)))

  data.frame(rsid = merged$snpid,
             rvar_row_idx = merged$rvar_row_idx,
             stringsAsFactors = FALSE)
}

build_R <- function(rds_file, snp_match) {
  R_full <- readRDS(rds_file)
  idx    <- snp_match$rvar_row_idx
  R_sub  <- R_full[idx, idx, drop = FALSE]
  rownames(R_sub) <- snp_match$rsid
  colnames(R_sub) <- snp_match$rsid
  R_sub
}

build_C <- function(qtl_df, snp_ids, isoform_ids) {
  p <- length(snp_ids); K <- length(isoform_ids)
  C <- matrix(0.0, nrow = p, ncol = K,
              dimnames = list(snp_ids, isoform_ids))
  for (k in seq_len(K)) {
    iso <- isoform_ids[k]
    sub <- qtl_df[qtl_df$isoform == iso & qtl_df$snp %in% snp_ids, , drop = FALSE]
    if (nrow(sub) == 0L) next
    row_idx <- match(sub$snp, snp_ids)
    C[row_idx, k] <- sub$beta
  }
  C
}

build_S <- function(expr_file, gene_isoform_map, gene_id, isoform_ids) {
  if (is.null(expr_file) || is.null(gene_isoform_map)) return(NULL)

  gim <- data.table::fread(gene_isoform_map, data.table = FALSE)
  all_ensts <- unique(gim$gene[gim$geneID == gene_id])
  target_ensts <- intersect(isoform_ids, all_ensts)
  if (length(target_ensts) == 0L)
    stop(sprintf("build_S: gene '%s' has no isoforms in gene_isoform_map", gene_id))

  expr <- data.table::fread(expr_file, data.table = FALSE)
  row_ids <- expr[[1]]
  expr    <- expr[, -1, drop = FALSE]

  keep <- match(target_ensts, row_ids)
  missing_ensts <- target_ensts[is.na(keep)]
  if (length(missing_ensts) > 0L)
    warning(sprintf("build_S: %d isoform(s) not found in expr_file: %s",
                    length(missing_ensts), paste(missing_ensts, collapse = ", ")))
  keep <- keep[!is.na(keep)]
  if (length(keep) == 0L)
    stop("build_S: no isoforms found in expression file")

  Y_raw <- t(as.matrix(expr[keep, , drop = FALSE]))
  rownames(Y_raw) <- NULL
  colnames(Y_raw) <- row_ids[keep]

  Y_scaled <- scale(Y_raw)
  S_full <- crossprod(Y_scaled) / (nrow(Y_scaled) - 1L)

  final_ensts <- intersect(isoform_ids, colnames(S_full))
  S_full[final_ensts, final_ensts, drop = FALSE]
}

# ── 主接口 ────────────────────────────────────────────────────────────────────

make_summary_stats <- function(gene_id, qtl_file, snp_pos_file, ld_dir, n,
                               expr_file = NULL, gene_isoform_map = NULL,
                               cis_window = 1e6) {
  qtl_df      <- load_qtl_for_gene(qtl_file, gene_id, gene_isoform_map)
  isoform_ids <- unique(qtl_df$isoform)
  qtl_snps    <- unique(qtl_df$snp)

  snp_pos_df  <- .load_snp_pos(snp_pos_file, qtl_snps)
  rvar_file   <- .select_ld_block(ld_dir, snp_pos_df)
  rds_file    <- sub("\\.Rvar$", ".RDS", rvar_file)
  snp_match   <- bridge_snp_ids(qtl_snps, snp_pos_file, rvar_file)

  R <- build_R(rds_file, snp_match)
  C <- build_C(qtl_df, snp_match$rsid, isoform_ids)
  S <- build_S(expr_file, gene_isoform_map, gene_id, isoform_ids)

  list(
    R           = R,
    C           = C,
    S           = S,
    n           = as.integer(n),
    snp_ids     = snp_match$rsid,
    isoform_ids = isoform_ids,
    n_snps      = nrow(R),
    n_isoforms  = ncol(C)
  )
}
