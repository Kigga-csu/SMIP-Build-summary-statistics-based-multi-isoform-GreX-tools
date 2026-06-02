# benchmark/criterion_calibration_analysis.R
#
# Reads criterion_benchmark.R v2 output and produces:
#   1. benchmark/figs/benchmark_r2_facet.svg  — ggplot2 faceted boxplot: one
#      facet per OAT config, free y-scale, fill=model×criterion, r2_oos
#   2. benchmark/figs/benchmark_f1_facet.svg  — same layout for F1
#      Each facet has its own y-scale so low-signal configs are not squished.
#      Red dashed line at y=0 in r2 plots; grey dotted at 0 and 1 in f1 plots.
#      Jitter points overlaid (alpha 0.22). Legend at the bottom (manuscript
#      style: SMIP/isotwas_manu_scripts/Figures). Needs ggplot2. SVG is written
#      first (svglite preferred, cairo svg() fallback); if SVG can't be produced
#      it falls back to a .pdf (base pdf device — no cairo/svglite needed).
#   3. benchmark/criterion_calibration_metrics.csv  — mean±sd per model×criterion
#   4. benchmark/criterion_calibration_report.md    — plain-text verdict
#
# Usage:
#   Rscript benchmark/criterion_calibration_analysis.R \
#     [--csv benchmark/criterion_calibration_v2.csv] \
#     [--out-dir benchmark/]

# ── 0. CLI ────────────────────────────────────────────────────────────────────
.argv <- commandArgs(trailingOnly = TRUE)
.get  <- function(flag, default) {
  i <- which(.argv == flag)
  if (length(i) && length(.argv) > i) .argv[i + 1L] else default
}

.root <- local({
  fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  sp <- if (length(fa)) normalizePath(sub("^--file=","",fa[1]), mustWork=FALSE)
        else getwd()
  d  <- if (!isTRUE(file.info(sp)$isdir)) dirname(sp) else sp
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
})

IN_CSV  <- .get("--csv",     file.path(.root, "benchmark", "criterion_calibration_v2.csv"))
OUT_DIR <- .get("--out-dir", file.path(.root, "benchmark"))

if (!file.exists(IN_CSV)) {
  cat("No CSV found at:", IN_CSV, "\n")
  cat("Run criterion_benchmark.R first, or pass --csv PATH\n")
  quit(status = 1)
}

dir.create(file.path(OUT_DIR, "figs"), showWarnings=FALSE, recursive=TRUE)

# ── 1. Load and validate data ─────────────────────────────────────────────────
df <- read.csv(IN_CSV, stringsAsFactors=FALSE)
cat(sprintf("Loaded %d rows from %s\n", nrow(df), IN_CSV))

required_cols <- c("config","sim_rep","h2","p_causal","model","criterion",
                   "r2_oos","f1","frobenius")
missing <- setdiff(required_cols, names(df))
if (length(missing))
  stop("Missing columns in CSV: ", paste(missing, collapse=", "),
       "\n  This script requires criterion_benchmark v2 output (one row per",
       " model×criterion×rep).\n  v1 CSV (per-lambda) is incompatible.")

# ── 2. Plot configuration ─────────────────────────────────────────────────────
MODELS_ORDERED <- c(
  "IndivEN.5cv",
  "MVSuSiE.fixed",
  "SuSiE.fixed",
  "SuSiE_inf.fixed",
  "UniEN.ebic",
  "SG_decoupled.ebic",
  "SG_decoupled.oracle",
  "SG_explicit.ebic",
  "SG_explicit.oracle"
)

COLS <- c(
  "IndivEN.5cv"         = "#f87171",   # red     — individual-level 5-fold-CV reference
  "MVSuSiE.fixed"       = "#fbbf24",   # amber   — MVSuSiE Bayesian (no λ tuning)
  "SuSiE.fixed"         = "#f472b6",   # pink    — SuSiE univariate Bayesian
  "SuSiE_inf.fixed"     = "#be185d",   # magenta — SuSiE-inf
  "UniEN.ebic"          = "#a3e635",   # lime    — univariate + EBIC
  "SG_decoupled.ebic"   = "#34d399",   # green   — decoupled + EBIC
  "SG_decoupled.oracle" = "#065f46",   # dk grn  — decoupled + ORACLE
  "SG_explicit.ebic"    = "#93c5fd",   # ltblue  — SG + EBIC
  "SG_explicit.oracle"  = "#1e3a8a"    # dk blue — SG + ORACLE
)

LEGEND_NAMES <- c(
  "IndivEN (5CV ref)",   "MVSuSiE (Bayes)",
  "SuSiE (Bayes)",       "SuSiE-inf",
  "UniEN+EBIC",          "SGdec+EBIC",
  "SGdec ORACLE",        "SG+EBIC",
  "SG ORACLE"
)

# ── 3. model_crit column; keep only recognised combinations ───────────────────
df$model_crit <- paste(df$model, df$criterion, sep=".")
present <- intersect(MODELS_ORDERED, unique(df$model_crit))
if (length(present) < 2)
  stop("Too few model×criterion combinations in CSV (found: ",
       paste(unique(df$model_crit), collapse=", "), ")")
df <- df[df$model_crit %in% present, ]
cat(sprintf("Model×criterion combinations: %s\n",
            paste(present, collapse=", ")))

# ── 4. Configs sorted by (h2, p_causal, p_share, K, nongenetic_corr) ──────────
cfg_cols <- intersect(c("config","h2","p_causal","p_share","K","nongenetic_corr"),
                      names(df))
combos   <- unique(df[, cfg_cols, drop=FALSE])

sort_cols <- intersect(c("h2","p_causal","p_share","K","nongenetic_corr"),
                       names(combos))
combos    <- combos[do.call(order, combos[sort_cols]), ]

# Config label shows every grid parameter present in the CSV (one per line).
cfg_labels <- sprintf("h2=%.2f", combos$h2)
if ("p_causal" %in% names(combos))
  cfg_labels <- paste0(cfg_labels, sprintf("\npc=%.3f", combos$p_causal))
if ("p_share" %in% names(combos))
  cfg_labels <- paste0(cfg_labels, sprintf("\nps=%.1f", combos$p_share))
if ("K" %in% names(combos))
  cfg_labels <- paste0(cfg_labels, sprintf("\nK=%d", combos$K))
if ("nongenetic_corr" %in% names(combos))
  cfg_labels <- paste0(cfg_labels, sprintf("\nnc=%.2f", combos$nongenetic_corr))

nC <- nrow(combos)
cat(sprintf("Configs in plot: %d\n", nC))

# ── 5. Faceted boxplot: one subplot per OAT config, independent y-axis ────────
SHORT_NAMES <- c(
  "IndivEN.5cv"         = "IndivEN",
  "MVSuSiE.fixed"       = "MVSuSiE",
  "SuSiE.fixed"         = "SuSiE",
  "SuSiE_inf.fixed"     = "SuSiE\ninf",
  "UniEN.ebic"          = "UniEN\nEBIC",
  "SG_decoupled.ebic"   = "SGdec\nEBIC",
  "SG_decoupled.oracle" = "SGdec\nORACLE",
  "SG_explicit.ebic"    = "SGexp\nEBIC",
  "SG_explicit.oracle"  = "SGexp\nORACLE"
)

# ── 5. Re-organised metric panels (one figure per metric × h2 × K) ────────────
# Replaces the old flat "one facet per config" layout (which crammed all 288
# parameter combos into a single grid and was unreadable). New structure, per
# request: for each metric ∈ {R2, F1} and each (h2, K), ONE figure whose
# subplots are a U(rows) × Pshare(cols) grid; each subplot has x=Pcausal,
# y=metric, boxplot+jitter coloured by model×criterion. All counts are read
# dynamically from the data (no hard-coded h2/K/Pcausal/Pshare/U counts).
# Logic lives in plot_metric_panels.R; we just source + call it here so the
# run_sim_real_LD_benchmark.sh pipeline (Step 2) emits the new panels.
PANELS_DIR <- file.path(OUT_DIR, "figs", "panels")
source(file.path(.root, "benchmark", "plot_metric_panels.R"))
plot_metric_panels(df, metrics = c("R2", "F1"), output_dir = PANELS_DIR)
cat(sprintf("Metric panels → %s/  (per metric × h2 × K)\n", PANELS_DIR))

# ── 6. Aggregate metrics CSV ──────────────────────────────────────────────────
agg_mean <- aggregate(cbind(r2_oos, f1, frobenius) ~ model + criterion + model_crit,
                      data=df, FUN=mean, na.rm=TRUE)
agg_sd   <- aggregate(cbind(r2_oos, f1, frobenius) ~ model_crit,
                      data=df, FUN=sd, na.rm=TRUE)
names(agg_sd)[-1] <- paste0(names(agg_sd)[-1], "_sd")
agg <- merge(agg_mean, agg_sd, by="model_crit")
agg <- agg[order(-agg$r2_oos), ]

metrics_csv <- file.path(OUT_DIR, "criterion_calibration_metrics.csv")
write.csv(agg, metrics_csv, row.names=FALSE)
cat(sprintf("CSV  → %s\n", metrics_csv))

# ── 7. Verdict ────────────────────────────────────────────────────────────────
# "oracle" rows are the best-by-test-r2 ceiling, not a shippable criterion, so
# they are excluded from the "best criterion" winner and reported separately.
f1_guard_thr <- 0.2 * max(agg$f1, na.rm=TRUE)
qualified    <- agg[!is.na(agg$f1) & agg$f1 >= f1_guard_thr, ]
non_ref      <- qualified[qualified$model != "IndivEN" & qualified$criterion != "oracle", ]
ref_rows     <- qualified[qualified$model == "IndivEN", ]
oracle_rows  <- agg[agg$criterion == "oracle", ]

winner    <- if (nrow(non_ref)     > 0) non_ref[which.max(non_ref$r2_oos),  ]     else NULL
best_ref  <- if (nrow(ref_rows)    > 0) ref_rows[which.max(ref_rows$r2_oos),]     else NULL
best_orac <- if (nrow(oracle_rows) > 0) oracle_rows[which.max(oracle_rows$r2_oos),] else NULL

# ── 8. Markdown report ────────────────────────────────────────────────────────
report_path <- file.path(OUT_DIR, "criterion_calibration_report.md")

make_table_row <- function(r)
  sprintf("| %s | %.4f | %.4f | %.4f | %.4f | %.4f |",
          r[["model_crit"]],
          as.numeric(r[["r2_oos"]]),  as.numeric(r[["r2_oos_sd"]]),
          as.numeric(r[["f1"]]),      as.numeric(r[["f1_sd"]]),
          as.numeric(r[["frobenius"]]))

report <- c(
  "# Criterion Calibration Benchmark Report",
  "",
  sprintf("**Input:** `%s`  ", basename(IN_CSV)),
  sprintf("**Date:** %s  ", format(Sys.time(), "%Y-%m-%d %H:%M")),
  sprintf("**Configs:** %d full-factorial  |  **Reps/config:** %d  |  **Total rows:** %d",
          nC, max(df$sim_rep, na.rm=TRUE), nrow(df)),
  "",
  "## Verdict",
  "",
  if (!is.null(winner))
    sprintf("**Best summary-stat criterion:** `%s`  (mean r2_oos=%.4f, mean f1=%.4f)",
            winner$model_crit, winner$r2_oos, winner$f1)
  else "**No qualified summary-stat criterion found.**",
  "",
  if (!is.null(best_orac))
    sprintf("**Best ORACLE ceiling (ideal params):** `%s`  (mean r2_oos=%.4f, mean f1=%.4f)",
            best_orac$model_crit, best_orac$r2_oos, best_orac$f1)
  else "",
  "",
  if (!is.null(best_ref))
    sprintf("**Individual-level reference (IndivEN):** mean r2_oos=%.4f, mean f1=%.4f",
            best_ref$r2_oos, best_ref$f1)
  else "",
  "",
  "## Aggregate Results (mean across all configs×reps, sorted by r2_oos)",
  "",
  "| Model×Criterion | r2_oos | r2_oos_sd | f1 | f1_sd | Frobenius |",
  "|---|---|---|---|---|---|",
  paste(apply(agg, 1, make_table_row), collapse="\n"),
  "",
  "## Notes",
  "- `ebic` = EBIC γ=0.5",
  "- `oracle` = ideal result: among the model's parameter grid, the B with the",
  "  best TRUE out-of-sample R² on the held-out test set (model-capacity ceiling,",
  "  NOT a shippable selector — it peeks at the test data)",
  "- `5cv` = IndivEN individual-level 5-fold cv.glmnet (λ=lambda.min, α per col",
  "  by holdout R²) — the gold-standard reference, NOT a summary-stat method",
  "- `fixed` = MVSuSiE Bayesian, no λ tuning / no grid search",
  "- Full factorial: h2 × p_causal × p_share × K × nongenetic_corr (every combo)",
  "- Metric panels: `figs/panels/{R2,F1}_h2-<h2>_K-<K>.png` — one figure per",
  "  metric × h2 × K; inside each, subplots are a U(rows) × Pshare(cols) grid",
  "  with x=Pcausal, y=metric, boxplot+jitter coloured by model×criterion.",
  "  (Counts of h2/K/Pcausal/Pshare/U are read dynamically from the data.)"
)
writeLines(report, report_path)
cat(sprintf("MD   → %s\n", report_path))

# ── 9. Console summary ────────────────────────────────────────────────────────
cat("\n--- Aggregate (sorted by r2_oos) ---\n")
cat(sprintf("%-25s  r2_oos   f1       frobenius\n", "model×criterion"))
cat(strrep("-", 56), "\n")
for (i in seq_len(nrow(agg))) {
  r <- agg[i, ]
  cat(sprintf("%-25s  %6.4f  %6.4f   %6.4f\n",
              r$model_crit, r$r2_oos, r$f1, r$frobenius))
}
if (!is.null(winner))
  cat(sprintf("\nVerdict: %s (r2_oos=%.4f)\n", winner$model_crit, winner$r2_oos))
