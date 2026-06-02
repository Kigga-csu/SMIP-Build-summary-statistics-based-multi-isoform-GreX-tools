# benchmark/plot_pumas_r2.R
# 画出每个 (h2 x p_causal) 组合下 r2_pick(PUMAS选中)与 r2_best(oracle上限)
# 的整体分布(并排箱线 + 抖动散点)。Base R only, 无 ggplot 依赖。
#
# 用法: Rscript benchmark/plot_pumas_r2.R [csv_path] [out_png]
#   默认 csv = ./pumas_univariate_control_partial_1500sample.csv
#   默认 png = benchmark/figs/pumas_r2_dist.png

args <- commandArgs(TRUE)
csv  <- if (length(args) >= 1) args[1] else
          "pumas_univariate_control_partial_1500sample.csv"
png_out <- if (length(args) >= 2) args[2] else
          "benchmark/figs/pumas_r2_dist.png"
stopifnot(file.exists(csv))
dir.create(dirname(png_out), showWarnings = FALSE, recursive = TRUE)

d <- read.csv(csv)

# 每个 (config, rep): r2_pick = strict 选中 λ 的 r2_oos; r2_best = max r2_oos
agg <- do.call(rbind, by(d, list(d$config, d$rep), function(g) {
  pk <- which.max(g$strict_score)
  data.frame(config = g$config[1], h2 = g$h2[1], p_causal = g$p_causal[1],
             r2_pick = g$r2_oos[pk], r2_best = max(g$r2_oos))
}))

combos <- unique(agg[, c("config", "h2", "p_causal")])
combos <- combos[order(combos$h2, combos$p_causal), ]
lab <- sprintf("h2=%.2f\npc=%.2f", combos$h2, combos$p_causal)
nC  <- nrow(combos)

# 箱线位置:每个 combo 两个箱(pick, best),组间留空
at_pick <- seq_len(nC) * 3 - 1
at_best <- seq_len(nC) * 3
box_dat <- list(); box_at <- c(); box_col <- c()
for (i in seq_len(nC)) {
  ci <- combos$config[i]
  box_dat[[length(box_dat) + 1]] <- agg$r2_pick[agg$config == ci]
  box_dat[[length(box_dat) + 1]] <- agg$r2_best[agg$config == ci]
  box_at <- c(box_at, at_pick[i], at_best[i])
  box_col <- c(box_col, "#6ea8fe", "#fbbf24")
}

png(png_out, width = 1200, height = 720, res = 120)
op <- par(mar = c(5, 5, 4, 2))
yr <- range(unlist(box_dat), na.rm = TRUE)
boxplot(box_dat, at = box_at, col = box_col, border = "#333333",
        outline = FALSE, xaxt = "n", ylim = yr,
        ylab = "out-of-sample R2  (r2_oos on test set)",
        main = sprintf("PUMAS-strict pick vs oracle ceiling: r2_oos distribution\n%s  (n_rep=%d/combo)",
                        basename(csv),
                        length(unique(d$rep))))
# 抖动散点显示整体分布
for (k in seq_along(box_dat)) {
  v <- box_dat[[k]]
  points(jitter(rep(box_at[k], length(v)), amount = 0.28), v,
         pch = 16, cex = 0.35,
         col = adjustcolor(box_col[k], alpha.f = 0.25))
}
abline(h = 0, lty = 2, col = "red")
axis(1, at = (at_pick + at_best) / 2, labels = lab, tick = FALSE,
     line = 0.5, cex.axis = 0.9)
legend("topleft", inset = 0.02, bty = "n",
       fill = c("#6ea8fe", "#fbbf24"),
       legend = c("r2_pick  (lambda chosen by PUMAS-strict)", "r2_best  (oracle ceiling = max r2_oos)"))
# 每个 combo 标注 mean regret
for (i in seq_len(nC)) {
  ci <- combos$config[i]
  rg <- mean(agg$r2_best[agg$config == ci] - agg$r2_pick[agg$config == ci])
  text((at_pick[i] + at_best[i]) / 2, yr[2],
       sprintf("regret\n%.3f", rg), cex = 0.7, col = "#444444")
}
par(op); dev.off()
cat("written:", png_out, "\n")
cat(sprintf("combos=%d  rows=%d  reps/combo=%d\n",
            nC, nrow(d), length(unique(d$rep))))
