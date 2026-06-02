#!/usr/bin/env Rscript
# =============================================================================
# plot_winrate.R
#
# "比例图"绘图脚本(仿 isoTWAS 论文 Fig2b `trackplot`:
#  SMIP/isotwas_manu_scripts/Figures/Fig2.R):
#   每次模拟取 argmax 模型,画各模型成为最优的比例(y = % of simulations best)。
#   箱线图不在此脚本内(沿用已有的 criterion_calibration_analysis.R)。
#
# 关键特性:**要画哪些模型由 --models 指定,不是结果里有啥就全画**。
#           win-rate 的 "best" 也只在所选模型之间竞争。
#
# 用法:
#   Rscript benchmark/plot_winrate.R \
#     --csv    benchmark_1500/benchmark_1500/criterion_calibration_v2.csv \
#     --models SG_decoupled.ebic,UniEN.ebic,MVSuSiE.fixed,IndivEN.5cv \
#     --metric r2_oos \
#     --out    benchmark/figs_winrate
#
#   # 省略 --models 时:用 CSV 里出现的全部 model.criterion(并打印清单)
#   # 省略 --metric 时:r2_oos(也可填 f1 / frobenius)
#
# 注意:把 *.oracle 放进 --models 会让它在 win-rate 里碾压其它模型(它偷看 test r2),
#       默认模型集已排除 oracle;需要"容量天花板"对照时再手动加入。
# =============================================================================

suppressMessages({
  library(ggplot2)
})
has_brewer <- requireNamespace("RColorBrewer", quietly = TRUE)

# ---- arg parsing -------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- which(args == flag)
  if (length(i) == 1 && i < length(args)) args[i + 1] else default
}
CSV     <- get_arg("--csv", "benchmark_1500/benchmark_1500/criterion_calibration_v2.csv")
METRIC  <- get_arg("--metric", "r2_oos")
OUT     <- get_arg("--out", "benchmark/figs_winrate")
MODELS_ARG <- get_arg("--models", NULL)   # comma-separated "model.criterion" keys
LABELS_ARG <- get_arg("--labels", NULL)   # 改名: "UniEN.ebic=SUMMIT,IndivEN.5cv=isoTWAS"
FONT_SCALE <- as.numeric(get_arg("--font-scale", "2.0"))  # 字号整体放大倍数(默认翻倍)

if (!file.exists(CSV)) stop(sprintf("CSV not found: %s", CSV))
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# ---- load --------------------------------------------------------------------
d <- read.csv(CSV, stringsAsFactors = FALSE)
d$mk <- paste(d$model, d$criterion, sep = ".")
if (!METRIC %in% names(d)) stop(sprintf("metric '%s' not a column. Have: %s",
                                        METRIC, paste(names(d), collapse = ", ")))
d <- d[is.finite(d[[METRIC]]), ]

all_mk <- sort(unique(d$mk))
cat("CSV 中出现的 model.criterion:\n  ", paste(all_mk, collapse = "\n   "), "\n", sep = "")

# ---- pick models -------------------------------------------------------------
if (!is.null(MODELS_ARG)) {
  MODELS <- trimws(strsplit(MODELS_ARG, ",")[[1]])
} else {
  # 默认:全部出现的模型,但排除 *.oracle(避免偷看 test 的天花板污染 win-rate)
  MODELS <- all_mk[!grepl("\\.oracle$", all_mk)]
}
missing <- setdiff(MODELS, all_mk)
if (length(missing)) warning(sprintf("这些 --models 不在 CSV 中,已忽略: %s",
                                     paste(missing, collapse = ", ")))
MODELS <- intersect(MODELS, all_mk)
if (length(MODELS) < 2) stop("至少需要 2 个有效模型才能比较 win-rate。")
if (any(grepl("\\.oracle$", MODELS)))
  message("⚠ 所选模型含 *.oracle —— 它会在 win-rate 里碾压其它模型(偷看 test r2)。")
cat("\n本次绘制的模型(", length(MODELS), "):", paste(MODELS, collapse = ", "), "\n\n", sep = "")

d <- d[d$mk %in% MODELS, ]
d$mk <- factor(d$mk, levels = MODELS)

# ---- 显示名映射 (mk -> 展示标签) ----------------------------------------------
LABELS <- character(0)
if (!is.null(LABELS_ARG)) {
  kv <- strsplit(trimws(strsplit(LABELS_ARG, ",")[[1]]), "=")
  LABELS <- setNames(vapply(kv, function(x) trimws(x[2]), ""),
                     vapply(kv, function(x) trimws(x[1]), ""))
}
disp_for <- function(mk) ifelse(mk %in% names(LABELS), unname(LABELS[mk]), mk)
DISP <- disp_for(MODELS)   # 图例顺序与 MODELS 对齐
if (length(LABELS)) cat("改名:", paste(sprintf("%s→%s", names(LABELS), LABELS), collapse=", "), "\n\n")

# ---- facet helpers (parsed labels like the paper) ----------------------------
d$nc_lab <- factor(paste0("sigma[h] == ", d$nongenetic_corr))
d$pc_lab <- factor(paste0("p[c] == ", d$p_causal))

pal <- if (has_brewer && length(MODELS) <= 8) {
  setNames(RColorBrewer::brewer.pal(max(3, length(MODELS)), "Dark2")[seq_along(MODELS)], MODELS)
} else NULL

s <- FONT_SCALE
base_theme <- theme_minimal() +
  theme(axis.text = element_text(size = 9 * s),
        axis.title = element_text(size = 11 * s),
        plot.title = element_text(size = 11 * s),
        legend.title = element_text(size = 10 * s),
        legend.text = element_text(size = 9 * s),
        strip.text = element_text(size = 9 * s),
        panel.spacing = unit(0.8, "lines"),
        legend.position = "bottom",
        legend.box = "horizontal",
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.background = element_blank(),
        axis.line = element_line(colour = "black"),
        legend.key.size = unit(0.25 * s, "cm"))

# ---- robust save -------------------------------------------------------------
# 不信任 try():cairo svg 在缺 X11 时只抛 warning 不抛 error。改为"存盘后检查文件
# 真的存在且非空"。矢量优先 svglite(无需 cairo)→ pdf;另外总出一份 png 便于预览。
has_svglite <- requireNamespace("svglite", quietly = TRUE)
.wrote <- function(f) file.exists(f) && file.info(f)$size > 0
save_one <- function(plot, file, width, height, device = NULL, dpi = NULL) {
  if (file.exists(file)) unlink(file)
  a <- list(filename = file, plot = plot, width = width, height = height)
  if (!is.null(device)) a$device <- device
  if (!is.null(dpi))    a$dpi <- dpi
  suppressWarnings(suppressMessages(try(do.call(ggsave, a), silent = TRUE)))
  .wrote(file)
}
save_fig <- function(plot, path_noext, width = 8, height = 5) {
  vec_ok <- FALSE
  if (has_svglite)
    vec_ok <- save_one(plot, paste0(path_noext, ".svg"), width, height, device = svglite::svglite)
  if (!vec_ok)
    vec_ok <- save_one(plot, paste0(path_noext, ".pdf"), width, height, device = grDevices::pdf)
  png_ok <- save_one(plot, paste0(path_noext, ".png"), width, height, dpi = 150)  # 预览
  if (!vec_ok && !png_ok) warning(sprintf("无法保存 %s(矢量+png 全失败)", path_noext))
  else cat("  写出:", path_noext,
           sprintf("[%s%s]", if (vec_ok) "vector " else "", if (png_ok) "png" else ""), "\n")
}

# ---- WIN-RATE / proportion-best (per (K, h2) file) ---------------------------
# (只画比例图;箱线图沿用已有脚本 criterion_calibration_analysis.R)
# 每个 (config, sim_rep) 取 argmax 模型;再按 (p_causal, p_share, nongenetic_corr) 求比例
make_winrate <- function(sub, kk, h2) {
  w <- reshape(sub[, c("config", "sim_rep", "mk", METRIC)],
               idvar = c("config", "sim_rep"), timevar = "mk", direction = "wide")
  mcols <- grep(paste0("^", METRIC, "\\."), names(w), value = TRUE)
  if (length(mcols) < 2) return(NULL)
  mat <- as.matrix(w[, mcols, drop = FALSE])
  best_idx <- apply(mat, 1, function(r) if (all(is.na(r))) NA_integer_ else which.max(r))
  w$best <- sub("^[^.]*\\.", "", mcols[best_idx])      # 还原 model.criterion 名
  # 把 facet 维度按 config 贴回(config 唯一对应一组参数)
  key <- unique(sub[, c("config", "p_causal", "p_share", "nongenetic_corr")])
  w <- merge(w, key, by = "config")
  w <- w[!is.na(w$best), ]

  # 比例:每个 (pc, ps, nc) 下各模型成为 best 的占比
  grid <- unique(w[, c("p_causal", "p_share", "nongenetic_corr")])
  rows <- do.call(rbind, lapply(seq_len(nrow(grid)), function(i) {
    g <- grid[i, ]
    sw <- w[w$p_causal == g$p_causal & w$p_share == g$p_share &
              w$nongenetic_corr == g$nongenetic_corr, ]
    data.frame(p_causal = g$p_causal, p_share = g$p_share,
               nongenetic_corr = g$nongenetic_corr,
               Model = MODELS,
               Proportion = as.numeric(table(factor(sw$best, levels = MODELS))) / nrow(sw))
  }))
  rows$Model <- factor(rows$Model, levels = MODELS)
  rows$nc_lab <- factor(paste0("sigma[h] == ", rows$nongenetic_corr))
  rows$pc_lab <- factor(paste0("p[c] == ", rows$p_causal))

  p <- ggplot(rows, aes(x = factor(p_share), y = Proportion,
                        color = Model, group = Model)) +
    facet_grid(nc_lab ~ pc_lab, labeller = label_parsed) +
    geom_line(linewidth = 0.6 * s) + geom_point(size = 1.4 * s) +
    scale_y_continuous(limits = c(0, 1)) +
    base_theme +
    labs(x = expression(p[shared]), y = "% of simulations with best model",
         color = "Model",
         title = bquote("Win-rate (proportion best):"~.(METRIC)~"  (K ="~.(kk)*","~h^2==.(h2)*")"))
  if (!is.null(pal)) p <- p + scale_color_manual(values = pal, breaks = MODELS, labels = DISP)
  else p <- p + scale_color_discrete(breaks = MODELS, labels = DISP)
  list(plot = p, data = rows)
}

# ---- loop over (K, h2) -------------------------------------------------------
Ks  <- sort(unique(d$K))
H2s <- sort(unique(d$h2))
winrate_all <- list()
for (kk in Ks) for (h2 in H2s) {
  sub <- d[d$K == kk & d$h2 == h2, ]
  if (!nrow(sub)) next
  tag <- sprintf("K%s_h2%s", kk, h2)
  wr <- make_winrate(sub, kk, h2)
  if (!is.null(wr)) {
    save_fig(wr$plot, file.path(OUT, paste0("winrate_", METRIC, "_", tag)), width = 9, height = 5.5)
    winrate_all[[tag]] <- cbind(K = kk, h2 = h2, wr$data)
  }
}

# ---- tidy win-rate table for the record --------------------------------------
if (length(winrate_all)) {
  wr_df <- do.call(rbind, winrate_all)
  write.csv(wr_df, file.path(OUT, paste0("winrate_table_", METRIC, ".csv")), row.names = FALSE)
  cat("\nwin-rate 明细表:", file.path(OUT, paste0("winrate_table_", METRIC, ".csv")), "\n")
}
cat("\n完成。输出目录:", OUT, "\n")
