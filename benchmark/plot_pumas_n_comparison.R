# benchmark/plot_pumas_n_comparison.R
#
# Compares PUMAS 4-model results between n=500 and n=1500.
# Reads two per-lambda long CSVs, summarises to per-(config,rep) via
# puc_summarize(), then produces faceted side-by-side boxplots.
#
# Usage:
#   Rscript benchmark/plot_pumas_n_comparison.R \
#     [csv_500]  [csv_1500]  [out_dir]
#
# Defaults:
#   csv_500  = benchmark/pumas_univariate_control_partial_500sample_all_set.csv
#   csv_1500 = benchmark/pumas_univariate_control_partial_1500sample_all_set.csv
#   out_dir  = benchmark/figs/

args <- commandArgs(trailingOnly = TRUE)

.root <- local({
  fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  sp <- if (length(fa)) normalizePath(sub("^--file=","",fa[1]), mustWork=FALSE)
        else getwd()
  d  <- if (!isTRUE(file.info(sp)$isdir)) dirname(sp) else sp
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})

csv_500  <- if (length(args) >= 1) args[1] else
  file.path(.root, "benchmark", "pumas_univariate_control_partial_500sample_all_set.csv")
csv_1500 <- if (length(args) >= 2) args[2] else
  file.path(.root, "benchmark", "pumas_univariate_control_partial_1500sample_all_set.csv")
out_dir  <- if (length(args) >= 3) args[3] else
  file.path(.root, "benchmark", "figs")

stopifnot(file.exists(csv_500),  file.exists(csv_1500))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ── 1. Summarise per-lambda long → per-(config,rep) wide ─────────────────────
puc_summarize <- function(df) {
  amax <- function(v) { v[!is.finite(v)] <- -Inf; which.max(v) }
  do.call(rbind, by(df, list(df$config, df$rep), function(g) {
    ir <- amax(g$strict_score)
    is <- amax(g$strict_score_std)
    io <- amax(g$r2_oos)
    data.frame(
      config   = g$config[1],   h2 = g$h2[1], p_causal = g$p_causal[1],
      rep      = g$rep[1],
      r2_pumas_raw = g$r2_oos[ir], f1_pumas_raw = g$f1[ir],
      r2_pumas_std = g$r2_oos[is], f1_pumas_std = g$f1[is],
      r2_oracle    = g$r2_oos[io], f1_oracle    = g$f1[io],
      r2_indiv     = g$r2_indiv[1], f1_indiv   = g$f1_indiv[1])
  }))
}

cat("Loading n=500  ...\n"); d5  <- read.csv(csv_500)
cat("Loading n=1500 ...\n"); d15 <- read.csv(csv_1500)

cat("Summarising n=500  ...\n"); S5  <- puc_summarize(d5)
cat("Summarising n=1500 ...\n"); S15 <- puc_summarize(d15)

cat(sprintf("n=500 : %d (config,rep) rows | configs: %s\n",
            nrow(S5),  paste(sort(unique(S5$config)),  collapse=" ")))
cat(sprintf("n=1500: %d (config,rep) rows | configs: %s\n",
            nrow(S15), paste(sort(unique(S15$config)), collapse=" ")))

# ── 2. Config grid (intersection of both) ────────────────────────────────────
combos <- merge(
  unique(S5[,  c("config","h2","p_causal")]),
  unique(S15[, c("config","h2","p_causal")]),
  by = c("h2","p_causal"))
combos <- combos[order(combos$h2, combos$p_causal), ]
cat(sprintf("Common configs: %d\n", nrow(combos)))

# ── 3. Colour scheme ──────────────────────────────────────────────────────────
MODELS <- c("pumas_raw", "pumas_std", "oracle", "indiv")
MODEL_LABELS <- c("PUMAS\nraw", "PUMAS\nstd", "Oracle\n(r2)", "Indiv\n(5CV)")

BASE_COLS <- c(
  pumas_raw = "#6ea8fe",
  pumas_std = "#34d399",
  oracle    = "#fbbf24",
  indiv     = "#f87171"
)
COL_500  <- sapply(BASE_COLS, function(c) adjustcolor(c, alpha.f = 0.42))
COL_1500 <- BASE_COLS

# ── 4. Faceted side-by-side boxplot ──────────────────────────────────────────
# Layout: 2 per model (n=500 lighter | n=1500 full), gap of 1 between models
# Positions per subplot: 1,2 | 4,5 | 7,8 | 10,11
STEP <- 3L
at_500  <- seq(1L, by = STEP, length.out = length(MODELS))
at_1500 <- seq(2L, by = STEP, length.out = length(MODELS))
centers <- at_500 + 0.5

facet_panel <- function(metric, S5, S15, combos, ref_lines) {
  nC     <- nrow(combos)
  nrow_g <- ceiling(sqrt(nC))
  ncol_g <- ceiling(nC / nrow_g)

  for (i in seq_len(nC)) {
    ci5  <- combos$config.x[i]
    ci15 <- combos$config.y[i]

    dat_500  <- lapply(MODELS, function(m)
      S5[[paste0(metric, "_", m)]][S5$config == ci5])
    dat_1500 <- lapply(MODELS, function(m)
      S15[[paste0(metric, "_", m)]][S15$config == ci15])

    all_vals <- c(unlist(dat_500), unlist(dat_1500))
    yr <- range(all_vals, na.rm = TRUE)
    pad <- diff(yr) * 0.12
    if (!is.finite(pad) || pad == 0) pad <- 0.05
    yr <- yr + c(-pad, pad)

    lbl <- sprintf("h2=%.2f  pc=%.3f", combos$h2[i], combos$p_causal[i])
    is_left <- ((i - 1L) %% ncol_g) == 0L

    # Build interleaved dat_list and at vector
    dat_all <- c()
    at_all  <- c()
    col_all <- c()
    brd_all <- c()
    for (mi in seq_along(MODELS)) {
      dat_all <- c(dat_all, list(dat_500[[mi]],  dat_1500[[mi]]))
      at_all  <- c(at_all,  at_500[mi],           at_1500[mi])
      col_all <- c(col_all, COL_500[MODELS[mi]],  COL_1500[MODELS[mi]])
      brd_all <- c(brd_all, "#888888",             "#333333")
    }

    boxplot(dat_all, at = at_all, col = col_all, border = brd_all,
            outline = FALSE, ylim = yr, xaxt = "n",
            ylab = if (is_left) metric else "",
            main = lbl, cex.main = 0.85, cex.lab = 0.82)

    # Jitter points
    for (ki in seq_along(dat_all)) {
      v <- dat_all[[ki]]
      v <- v[is.finite(v)]
      if (!length(v)) next
      points(jitter(rep(at_all[ki], length(v)), amount = 0.22), v,
             pch = 16, cex = 0.32, col = adjustcolor(col_all[ki], alpha.f = 0.35))
    }

    for (rl in ref_lines)
      if (rl$h >= yr[1] && rl$h <= yr[2])
        abline(h = rl$h, lty = rl$lty, col = rl$col)

    axis(1, at = centers, labels = MODEL_LABELS, tick = FALSE, cex.axis = 0.68)
  }

  # Empty trailing cells
  n_empty <- nrow_g * ncol_g - nC
  for (i in seq_len(n_empty)) plot.new()
}

draw_n_legend <- function() {
  par(fig = c(0, 1, 0, 1), oma = c(0,0,0,0), mar = c(0,0,0,0), new = TRUE)
  # n=500 vs n=1500 marker
  legend("bottom", inset = 0.01, bty = "n", horiz = TRUE, cex = 0.78,
         legend = c("n = 500  (light)", "n = 1500 (dark)",
                    "PUMAS-raw", "PUMAS-std", "Oracle", "Indiv 5CV"),
         fill   = c("grey75", "grey30",
                    BASE_COLS["pumas_raw"], BASE_COLS["pumas_std"],
                    BASE_COLS["oracle"],    BASE_COLS["indiv"]),
         border = c("#888888","#333333","#333333","#333333","#333333","#333333"),
         xpd = TRUE)
}

nC     <- nrow(combos)
nrow_g <- ceiling(sqrt(nC))
ncol_g <- ceiling(nC / nrow_g)
pw <- ncol_g * 460L + 60L
ph <- nrow_g * 400L + 130L

# R² comparison
png_r2 <- file.path(out_dir, "pumas_n_comparison_r2.png")
png(png_r2, width = pw, height = ph, res = 120)
op <- par(mfrow = c(nrow_g, ncol_g), mar = c(4.5, 3.8, 2.8, 0.6),
          oma = c(4.5, 0, 2.8, 0))
facet_panel("r2", S5, S15, combos,
            list(list(h = 0, lty = 2, col = "red")))
mtext("Out-of-sample R²  —  n=500 vs n=1500  (PUMAS univariate control)",
      outer = TRUE, line = 1.0, cex = 1.05)
draw_n_legend()
par(op); dev.off()
cat(sprintf("PNG → %s\n", png_r2))

# F1 comparison
png_f1 <- file.path(out_dir, "pumas_n_comparison_f1.png")
png(png_f1, width = pw, height = ph, res = 120)
op <- par(mfrow = c(nrow_g, ncol_g), mar = c(4.5, 3.8, 2.8, 0.6),
          oma = c(4.5, 0, 2.8, 0))
facet_panel("f1", S5, S15, combos,
            list(list(h = 0, lty = 3, col = "grey60"),
                 list(h = 1, lty = 3, col = "grey60")))
mtext("Support F1  —  n=500 vs n=1500  (PUMAS univariate control)",
      outer = TRUE, line = 1.0, cex = 1.05)
draw_n_legend()
par(op); dev.off()
cat(sprintf("PNG → %s\n", png_f1))

# ── 5. Per-config summary table ───────────────────────────────────────────────
cat("\n── Per-config means (n=500 vs n=1500) ──────────────────────────────────\n")
cat(sprintf("%-24s  %6s %6s %6s %6s  |  %6s %6s %6s %6s\n",
            "config",
            "r2_pr","r2_or","r2_iv","f1_pr",
            "r2_pr","r2_or","r2_iv","f1_pr"))
cat(sprintf("%-24s  %s  |  %s\n", "", "── n=500 ───────────────────",
            "── n=1500 ──────────────────"))

for (i in seq_len(nrow(combos))) {
  ci5  <- combos$config.x[i]; ci15 <- combos$config.y[i]
  g5   <- S5[S5$config   == ci5,  ]
  g15  <- S15[S15$config == ci15, ]
  cat(sprintf("h2=%.2f pc=%.3f           %6.3f %6.3f %6.3f %6.3f  |  %6.3f %6.3f %6.3f %6.3f\n",
              combos$h2[i], combos$p_causal[i],
              mean(g5$r2_pumas_raw, na.rm=TRUE),
              mean(g5$r2_oracle,    na.rm=TRUE),
              mean(g5$r2_indiv,     na.rm=TRUE),
              mean(g5$f1_pumas_raw, na.rm=TRUE),
              mean(g15$r2_pumas_raw, na.rm=TRUE),
              mean(g15$r2_oracle,    na.rm=TRUE),
              mean(g15$r2_indiv,     na.rm=TRUE),
              mean(g15$f1_pumas_raw, na.rm=TRUE)))
}
cat("\nColumns: r2_pumas_raw | r2_oracle | r2_indiv | f1_pumas_raw\n")
