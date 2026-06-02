# benchmark/plot_metric_panels.R
# ──────────────────────────────────────────────────────────────────────────────
# Re-organised benchmark plots (replaces the flat one-facet-per-config layout of
# criterion_calibration_analysis.R, which crammed every parameter combo into one
# grid and was hard to read).
#
# New structure, per the requested sketch:
#
#   metric  (R2 | F1)
#   └── h2
#       └── K
#           └── ONE combined figure
#               ├── rows    : U   (nongenetic_corr)
#               ├── columns : Pshare
#               └── each subplot:
#                     x-axis : Pcausal
#                     y-axis : the metric (R2 or F1)
#                     boxplot + jittered raw points, split/coloured by model
#
#   ⇒ for each metric, n_h2 × n_K figures  (2 × n_h2 × n_K total).
#
# EVERYTHING is read dynamically from the data — NO parameter count is hard-coded.
# The numbers of h2 / K / Pcausal / Pshare / U are discovered via unique() and the
# subplot grid + figure size adapt automatically. Missing (U, Pshare) panels are
# drawn as "No data" instead of erroring.
#
# Usage:
#   Rscript benchmark/plot_metric_panels.R \
#     [--csv benchmark/criterion_calibration_v2.csv] \
#     [--out-dir benchmark/figs/panels]
# or source() it and call plot_metric_panels(df, metrics, output_dir) directly.

suppressPackageStartupMessages(library(ggplot2))

# ── COLUMN-NAME MAPPING ───────────────────────────────────────────────────────
# Edit here if your CSV uses different column names. The metric columns are
# referenced via METRIC_MAP (display label -> data column).
COL_H2      <- "h2"               # heritability
COL_K       <- "K"               # number of isoforms
COL_PCAUSAL <- "p_causal"        # causal-SNP fraction          (x-axis)
COL_PSHARE  <- "p_share"         # cross-isoform shared fraction (columns)
COL_U       <- "nongenetic_corr" # non-genetic co-expression noise (rows)
COL_MODEL   <- "model"           # model name
COL_CRIT    <- "criterion"       # criterion name
# model×criterion combined key used for colour/fill (built below if absent)
COL_GROUP   <- "model_crit"

# display label -> underlying metric column
METRIC_MAP <- c(R2 = "r2_oos", F1 = "f1")

# ── Model colour palette + legend labels (mirrors criterion_calibration_analysis.R)
# Any model_crit not listed here still plots, with a grey fallback colour.
MODELS_ORDERED <- c(
  "IndivEN.5cv", "MVSuSiE.fixed", "SuSiE.fixed", "SuSiE_inf.fixed",
  "UniEN.ebic", "SG_decoupled.ebic", "SG_decoupled.oracle",
  "SG_explicit.ebic", "SG_explicit.oracle"
)
MODEL_COLS <- c(
  "IndivEN.5cv"         = "#f87171", "MVSuSiE.fixed"       = "#fbbf24",
  "SuSiE.fixed"         = "#f472b6", "SuSiE_inf.fixed"     = "#be185d",
  "UniEN.ebic"          = "#a3e635", "SG_decoupled.ebic"   = "#34d399",
  "SG_decoupled.oracle" = "#065f46", "SG_explicit.ebic"    = "#93c5fd",
  "SG_explicit.oracle"  = "#1e3a8a"
)
MODEL_LABELS <- c(
  "IndivEN.5cv" = "IndivEN (5CV)",  "MVSuSiE.fixed" = "MVSuSiE",
  "SuSiE.fixed" = "SuSiE",          "SuSiE_inf.fixed" = "SuSiE-inf",
  "UniEN.ebic"  = "UniEN+EBIC",     "SG_decoupled.ebic" = "SGdec+EBIC",
  "SG_decoupled.oracle" = "SGdec ORACLE", "SG_explicit.ebic" = "SG+EBIC",
  "SG_explicit.oracle"  = "SG ORACLE"
)

# ── helpers ───────────────────────────────────────────────────────────────────

# Numeric-aware sort of unique values (falls back to plain sort for non-numeric).
.uniq_sorted <- function(x) {
  u <- unique(x[!is.na(x)])
  suppressWarnings(num <- as.numeric(as.character(u)))
  if (!any(is.na(num))) u[order(num)] else sort(u)
}

# Pretty, compact numeric label (drops trailing zeros): 0.050 -> "0.05", 5 -> "5".
.fmt <- function(x) {
  if (is.numeric(x)) format(x, trim = TRUE, drop0trailing = TRUE) else as.character(x)
}

# Filesystem-safe token: 0.05 -> "0p05", "-" -> "m".
.safe <- function(x) {
  s <- .fmt(x)
  s <- gsub("\\.", "p", s)
  s <- gsub("-",  "m", s)
  gsub("[^A-Za-z0-9p]", "_", s)
}

# Publication writer: high-DPI PNG (dpi=600, tight white bg) PLUS an editable
# vector SVG companion when svglite is available (preferred for journals). PNG
# device order: ragg → cairo → base; if no raster device works at all, falls
# back to a .pdf instead of crashing.
.save_fig <- function(plot, path_base, width, height, dpi = 600) {
  png_path <- paste0(path_base, ".png")
  dir.create(dirname(png_path), showWarnings = FALSE, recursive = TRUE)

  # ── editable vector companion (non-fatal) ──
  if (requireNamespace("svglite", quietly = TRUE))
    tryCatch(ggsave(paste0(path_base, ".svg"), plot, device = svglite::svglite,
                    width = width, height = height, units = "in", bg = "white",
                    limitsize = FALSE),
             error = function(e) NULL)

  # ── high-resolution raster (the primary deliverable) ──
  ok <- FALSE
  if (requireNamespace("ragg", quietly = TRUE)) {
    ok <- tryCatch({
      ggsave(png_path, plot, device = ragg::agg_png,
             width = width, height = height, units = "in", dpi = dpi,
             bg = "white", limitsize = FALSE); TRUE
    }, error = function(e) FALSE)
  }
  if (!ok) ok <- tryCatch({
    ggsave(png_path, plot, device = "png", type = "cairo",
           width = width, height = height, units = "in", dpi = dpi,
           bg = "white", limitsize = FALSE); TRUE
  }, error = function(e) FALSE)
  if (!ok) ok <- tryCatch({
    ggsave(png_path, plot, device = "png",
           width = width, height = height, units = "in", dpi = dpi,
           bg = "white", limitsize = FALSE); TRUE
  }, error = function(e) FALSE)
  if (!ok) {
    pdf_path <- paste0(path_base, ".pdf")
    ggsave(pdf_path, plot, device = "pdf",
           width = width, height = height, units = "in", limitsize = FALSE)
    message("  NOTE: no raster device available — wrote ", basename(pdf_path),
            " instead of PNG.")
    return(invisible(pdf_path))
  }
  invisible(png_path)
}

# Dynamic, data-fitted y-limits for one figure (shared across its U×Pshare
# panels so they stay comparable, but NOT the fixed [0,1] that squished the
# low-signal figures). Bounded metrics (R2, F1) live in [0,1]; we fit to the
# actual data range with a small symmetric pad and never drop below 0.
.dynamic_ylim <- function(values) {
  v <- values[is.finite(values)]
  if (!length(v)) return(c(0, 1))
  rng <- range(v)
  pad <- 0.04 * diff(rng)
  if (!is.finite(pad) || pad <= 0) pad <- 0.02
  c(max(0, rng[1] - pad), rng[2] + pad)
}

# ── unified publication theme (Nature quantitative-grid style) ────────────────
# theme_classic draws ONLY the left + bottom axis lines (no top/right frame),
# which is exactly the requested "no top/right border" look. A single very faint
# horizontal grid is kept as a value reference; everything else is stripped.
.panel_theme <- function(base = 11) {
  theme_classic(base_size = base) +
    theme(
      plot.title          = element_text(face = "bold", size = base + 3,
                                         margin = margin(b = 6)),
      plot.title.position = "plot",
      axis.line           = element_line(linewidth = 0.3, colour = "grey20"),
      axis.ticks          = element_line(linewidth = 0.3, colour = "grey20"),
      axis.text           = element_text(size = base - 2, colour = "grey25"),
      axis.title          = element_text(size = base),
      strip.text.x        = element_text(face = "bold", size = base - 1),
      strip.text.y        = element_text(face = "bold", size = base - 1, angle = -90),
      strip.background    = element_blank(),
      panel.grid.major.y  = element_line(linewidth = 0.25, colour = "grey90"),
      panel.spacing       = unit(1.0, "lines"),
      legend.position     = "bottom",
      legend.title        = element_blank(),
      legend.text         = element_text(size = base - 1),
      legend.key.size     = unit(0.4, "cm"),
      plot.margin         = margin(8, 12, 6, 8)
    )
}

# ── ONE combined figure for a fixed (metric, h2, K) ───────────────────────────
.plot_one_hk <- function(df_hk, metric_label, metric_col, output_dir,
                         h2_value, k_value) {
  u_vals  <- .uniq_sorted(df_hk[[COL_U]])
  ps_vals <- .uniq_sorted(df_hk[[COL_PSHARE]])
  pc_vals <- .uniq_sorted(df_hk[[COL_PCAUSAL]])
  n_rows  <- max(1L, length(u_vals))
  n_cols  <- max(1L, length(ps_vals))

  # Ordered factors → consistent row/col/x order, keep empty combos (drop=FALSE).
  d <- df_hk
  d$.x   <- factor(vapply(d[[COL_PCAUSAL]], .fmt, ""),
                   levels = vapply(pc_vals, .fmt, ""))
  d$.row <- factor(vapply(d[[COL_U]],      .fmt, ""), levels = vapply(u_vals,  .fmt, ""))
  d$.col <- factor(vapply(d[[COL_PSHARE]], .fmt, ""), levels = vapply(ps_vals, .fmt, ""))
  d$.grp <- d[[COL_GROUP]]

  # model colour/label restricted to those present (preserve canonical order)
  present <- intersect(MODELS_ORDERED, unique(d$.grp))
  extra   <- setdiff(unique(d$.grp), present)          # unknown models → grey
  present <- c(present, extra)
  d$.grp  <- factor(d$.grp, levels = present)
  fills   <- ifelse(present %in% names(MODEL_COLS), MODEL_COLS[present], "#9ca3af")
  labs_g  <- ifelse(present %in% names(MODEL_LABELS), MODEL_LABELS[present], present)

  # "No data" annotations for empty (U, Pshare) cells.
  full   <- expand.grid(.row = levels(d$.row), .col = levels(d$.col),
                        stringsAsFactors = FALSE)
  have   <- unique(d[, c(".row", ".col")])
  miss   <- full[!do.call(paste, full) %in% do.call(paste, have), , drop = FALSE]
  miss_df <- NULL
  if (nrow(miss) > 0) {
    miss_df <- data.frame(
      .row  = factor(miss$.row, levels = levels(d$.row)),
      .col  = factor(miss$.col, levels = levels(d$.col)),
      .x    = factor(levels(d$.x)[ceiling(length(levels(d$.x)) / 2)],
                     levels = levels(d$.x)),
      .y    = 0.5, label = "No data", stringsAsFactors = FALSE)
  }

  lab_row <- function(v) paste0("U = ",      v)   # right strips
  lab_col <- function(v) paste0("Pshare = ", v)   # top strips

  # Dynamic y-range fitted to THIS figure's data (shared across its panels) —
  # replaces the fixed [0,1] that squished low-signal figures into a sliver.
  ylim <- .dynamic_ylim(d[[metric_col]])
  if (!is.null(miss_df)) miss_df$.y <- mean(ylim)   # centre "No data" in-range

  g <- ggplot(d, aes(x = .x, y = .data[[metric_col]], fill = .grp)) +
    geom_boxplot(outlier.shape = NA, width = 0.7, linewidth = 0.25,
                 colour = "grey30", alpha = 0.9,
                 position = position_dodge(width = 0.8)) +
    geom_point(aes(colour = .grp),
               position = position_jitterdodge(jitter.width = 0.12,
                                                dodge.width = 0.8),
               size = 0.35, alpha = 0.22, stroke = 0, show.legend = FALSE) +
    facet_grid(rows = vars(.row), cols = vars(.col), drop = FALSE,
               labeller = labeller(.row = lab_row, .col = lab_col)) +
    scale_fill_manual(values = fills, breaks = present, labels = labs_g,
                      drop = FALSE) +
    scale_colour_manual(values = fills, breaks = present, guide = "none") +
    scale_y_continuous(expand = expansion(mult = c(0.01, 0.03))) +
    coord_cartesian(ylim = ylim) +
    labs(title = sprintf("%s  |  h2 = %s,  K = %s",
                         metric_label, .fmt(h2_value), .fmt(k_value)),
         x = "Pcausal", y = metric_label) +
    guides(fill = guide_legend(nrow = 1, byrow = TRUE,
                               override.aes = list(alpha = 1, size = 0))) +
    .panel_theme()

  if (!is.null(miss_df))
    g <- g + geom_text(data = miss_df, inherit.aes = FALSE,
                       aes(x = .x, y = .y, label = label),
                       colour = "grey55", size = 3.4, fontface = "italic")

  # adaptive size: each panel ~3.8in wide, ~3.0in tall + room for title & legend
  fig_w <- max(6, n_cols * 3.8 + 1.5)
  fig_h <- max(4, n_rows * 3.0 + 1.5)

  fname <- sprintf("%s_h2-%s_K-%s", metric_label, .safe(h2_value), .safe(k_value))
  out   <- .save_fig(g, file.path(output_dir, fname), fig_w, fig_h)
  message(sprintf("  wrote %s  (%d rows[U] × %d cols[Pshare], %d Pcausal)",
                  basename(out), n_rows, n_cols, length(pc_vals)))
  invisible(out)
}

# ── PUBLIC ENTRY POINT ────────────────────────────────────────────────────────
# df          : benchmark data frame (long; one row per model×criterion×rep)
# metrics     : display labels to plot; must be keys of METRIC_MAP
# output_dir  : created if absent; one PNG per (metric, h2, K)
plot_metric_panels <- function(df,
                               metrics    = c("R2", "F1"),
                               output_dir = "benchmark/figs/panels") {
  dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

  # build the model×criterion grouping column if not already there
  if (!COL_GROUP %in% names(df)) {
    if (all(c(COL_MODEL, COL_CRIT) %in% names(df)))
      df[[COL_GROUP]] <- paste(df[[COL_MODEL]], df[[COL_CRIT]], sep = ".")
    else if (COL_MODEL %in% names(df))
      df[[COL_GROUP]] <- df[[COL_MODEL]]
    else
      stop("Cannot build grouping column: need '", COL_GROUP, "' or '",
           COL_MODEL, "' in the data.")
  }

  need <- c(COL_H2, COL_K, COL_PCAUSAL, COL_PSHARE, COL_U)
  miss <- setdiff(need, names(df))
  if (length(miss))
    stop("Missing columns: ", paste(miss, collapse = ", "),
         "  (edit the COL_* mapping at the top of this script)")

  for (metric_label in metrics) {
    metric_col <- METRIC_MAP[[metric_label]]
    if (is.null(metric_col) || !metric_col %in% names(df)) {
      message("Skipping metric '", metric_label, "' (column not found).")
      next
    }
    h2_vals <- .uniq_sorted(df[[COL_H2]])
    k_vals  <- .uniq_sorted(df[[COL_K]])
    message(sprintf("[%s] %d h2 × %d K = %d figures",
                    metric_label, length(h2_vals), length(k_vals),
                    length(h2_vals) * length(k_vals)))
    for (h2v in h2_vals) for (kv in k_vals) {
      df_hk <- df[df[[COL_H2]] == h2v & df[[COL_K]] == kv, , drop = FALSE]
      if (nrow(df_hk) == 0) next
      .plot_one_hk(df_hk, metric_label, metric_col, output_dir, h2v, kv)
    }
  }
  invisible(output_dir)
}

# ── script mode ───────────────────────────────────────────────────────────────
if (sys.nframe() == 0L && !interactive()) {
  argv <- commandArgs(trailingOnly = TRUE)
  getf <- function(flag, def) { i <- which(argv == flag)
    if (length(i) && length(argv) > i) argv[i + 1L] else def }
  root <- local({
    fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
    sp <- if (length(fa)) normalizePath(sub("^--file=", "", fa[1]), mustWork = FALSE) else getwd()
    d  <- if (!isTRUE(file.info(sp)$isdir)) dirname(sp) else sp
    while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
    d
  })
  in_csv  <- getf("--csv",     file.path(root, "benchmark", "criterion_calibration_v2.csv"))
  out_dir <- getf("--out-dir", file.path(root, "benchmark", "figs", "panels"))
  if (!file.exists(in_csv)) { cat("No CSV at:", in_csv, "\n"); quit(status = 1) }
  df <- read.csv(in_csv, stringsAsFactors = FALSE)
  cat(sprintf("Loaded %d rows from %s\n", nrow(df), in_csv))
  plot_metric_panels(df, metrics = c("R2", "F1"), output_dir = out_dir)
  cat("Done. Figures in:", out_dir, "\n")
}
