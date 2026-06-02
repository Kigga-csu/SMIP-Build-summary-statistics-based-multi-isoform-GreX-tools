# benchmark/plot_pumas_models.R
# 每个 (h2 x p_causal) 组合下,4 种模型的 R2 与 F1 分布对比:
#   pumas_raw  : 现 PUMAS 评分选中的 summary 模型
#   pumas_std  : §5a 权重标准化后 PUMAS 评分选中的 summary 模型
#   oracle     : 真 r2_oos 最优系数组合的 summary 模型
#   indiv      : 个体级数据 5CV 弹性网(理想性能)
# 两面板:上 = R2,下 = F1。Base R only。
#
# 用法: Rscript benchmark/plot_pumas_models.R [long_csv] [out_png]
#   long_csv 默认 benchmark/pumas_univariate_control_partial.csv
#   也可直接传 *_summary.csv(已是每 (config,rep) 一行)

args <- commandArgs(TRUE)
csv  <- if (length(args) >= 1) args[1] else
          "benchmark/pumas_univariate_control_partial.csv"
png_out <- if (length(args) >= 2) args[2] else
          "benchmark/figs/pumas_models_cmp.png"
stopifnot(file.exists(csv))
dir.create(dirname(png_out), showWarnings = FALSE, recursive = TRUE)

.root <- local({
  d <- normalizePath(getwd())
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})
source(file.path(.root, "benchmark", "pumas_univariate_control.R"))

d <- read.csv(csv)
S <- if ("r2_pumas_raw" %in% names(d)) d else puc_summarize(d)  # accept either

combos <- unique(S[, c("config", "h2", "p_causal")])
combos <- combos[order(combos$h2, combos$p_causal), ]
lab    <- sprintf("h2=%.2f\npc=%.2f", combos$h2, combos$p_causal)
nC     <- nrow(combos)

models <- c("pumas_raw", "pumas_std", "oracle", "indiv")
cols   <- c(pumas_raw = "#6ea8fe", pumas_std = "#34d399",
            oracle = "#fbbf24", indiv = "#f87171")

panel <- function(metric, ttl) {
  step <- length(models) + 1
  at <- c(); dat <- list(); bcol <- c()
  for (i in seq_len(nC)) {
    ci <- combos$config[i]
    for (m in seq_along(models)) {
      v <- S[[paste0(metric, "_", models[m])]][S$config == ci]
      dat[[length(dat) + 1]] <- v
      at  <- c(at, (i - 1) * step + m)
      bcol <- c(bcol, cols[models[m]])
    }
  }
  yr <- range(unlist(dat), na.rm = TRUE)
  boxplot(dat, at = at, col = bcol, border = "#333333", outline = FALSE,
          xaxt = "n", ylim = yr, ylab = metric,
          main = ttl)
  for (k in seq_along(dat)) {
    v <- dat[[k]]
    points(jitter(rep(at[k], length(v)), amount = 0.3), v, pch = 16,
           cex = 0.3, col = adjustcolor(bcol[k], alpha.f = 0.22))
  }
  if (metric == "f1") abline(h = c(0, 1), lty = 3, col = "grey60")
  else abline(h = 0, lty = 2, col = "red")
  centers <- ((seq_len(nC) - 1) * step) + (length(models) + 1) / 2
  axis(1, at = centers, labels = lab, tick = FALSE, cex.axis = 0.85)
  legend("topleft", inset = 0.01, bty = "n", horiz = TRUE,
         fill = cols, legend = names(cols), cex = 0.85)
}

png(png_out, width = 1300, height = 1000, res = 120)
op <- par(mfrow = c(2, 1), mar = c(4.5, 5, 3.5, 1))
panel("r2", sprintf("Out-of-sample R2 by model  —  %s", basename(csv)))
panel("f1", "Support F1 by model")
par(op); dev.off()
cat("written:", png_out, "  combos:", nC,
    "  (config,rep) rows:", nrow(S), "\n")
