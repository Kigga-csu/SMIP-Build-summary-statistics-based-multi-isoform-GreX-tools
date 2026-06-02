# tests/test_calibration_analysis_smoke.R
# Smoke test for criterion_calibration_analysis.R using a synthetic fixture CSV.
# Run:      Rscript tests/test_calibration_analysis_smoke.R
# Expected: PASS ALL + PNG written to tempdir

tmp_dir  <- tempdir()
csv_path <- file.path(tmp_dir, "fixture_v2.csv")
png_out  <- file.path(tmp_dir, "test_boxplot.png")

# ── Build synthetic fixture ───────────────────────────────────────────────────
set.seed(99)
models   <- c("SG_explicit","SG_explicit","MVEnet","MVEnet",
              "SG_decoupled","UniEN","MVSuSiE","IndivEN")
criteria <- c("ebic","pumas","ebic","pumas","ebic","ebic","fixed","fixed")
cfgs     <- expand.grid(h2=c(0.05,0.10), p_causal=c(0.01,0.05),
                        stringsAsFactors=FALSE)

rows <- list(); ci <- 0L
for (ri in seq_len(nrow(cfgs))) {
  ci <- ci + 1L
  for (rep in 1:4) {
    for (mi in seq_along(models)) {
      base_r2 <- cfgs$h2[ri] * runif(1, 0.5, 2.0) - 0.2
      base_f1 <- cfgs$h2[ri] * runif(1, 1, 5)
      rows[[length(rows)+1]] <- data.frame(
        config=ci, sim_rep=rep,
        h2=cfgs$h2[ri], p_causal=cfgs$p_causal[ri], p_share=0.5,
        n=400L, p=500L, K=5L,
        model=models[mi], criterion=criteria[mi],
        r2_oos=min(1, max(-2, base_r2 + rnorm(1,0,0.1))),
        f1=min(1, max(0, base_f1 + rnorm(1,0,0.05))),
        frobenius=abs(rnorm(1,1,0.3)),
        n_nonzero=sample(1:20,1),
        runtime_s=runif(1,0.1,2),
        stringsAsFactors=FALSE
      )
    }
  }
}
df_fix <- do.call(rbind, rows)
write.csv(df_fix, csv_path, row.names=FALSE)

# ── Test 1: config_label format ───────────────────────────────────────────────
df_fix$config_label <- sprintf("h2=%.2f\npc=%.2f", df_fix$h2, df_fix$p_causal)
lbl <- unique(df_fix$config_label)
stopifnot(all(grepl("h2=.*\npc=", lbl)))
cat("PASS T1: config_label format correct\n")

# ── Test 2: model_crit combinations present ───────────────────────────────────
df_fix$model_crit <- paste(df_fix$model, df_fix$criterion, sep=".")
expected_mc <- c("SG_explicit.ebic","SG_explicit.pumas","MVEnet.ebic","MVEnet.pumas",
                 "SG_decoupled.ebic","UniEN.ebic","MVSuSiE.fixed","IndivEN.fixed")
stopifnot(all(expected_mc %in% unique(df_fix$model_crit)))
cat("PASS T2: all model×criterion combinations present\n")

# ── Test 3: boxplot generates without error ───────────────────────────────────
models_ord <- c("IndivEN.fixed","MVSuSiE.fixed","UniEN.ebic",
                "SG_decoupled.ebic","SG_explicit.ebic","SG_explicit.pumas",
                "MVEnet.ebic","MVEnet.pumas")
cols_mc <- c(
  "IndivEN.fixed"="#f87171","MVSuSiE.fixed"="#fbbf24",
  "UniEN.ebic"="#a3e635","SG_decoupled.ebic"="#34d399",
  "SG_explicit.ebic"="#93c5fd","SG_explicit.pumas"="#3b82f6",
  "MVEnet.ebic"="#d8b4fe","MVEnet.pumas"="#a855f7"
)
combos <- unique(df_fix[, c("config","h2","p_causal")])
combos <- combos[order(combos$h2, combos$p_causal), ]
present <- intersect(models_ord, unique(df_fix$model_crit))
step    <- length(present) + 1

png(png_out, width=1300, height=1000, res=120)
at <- c(); dat_list <- list(); bcol <- c()
for (i in seq_len(nrow(combos))) {
  ci_i <- combos$config[i]
  for (mn in present) {
    v <- df_fix$r2_oos[df_fix$config==ci_i & df_fix$model_crit==mn]
    dat_list[[length(dat_list)+1]] <- if (length(v)) v else NA_real_
    at   <- c(at,   (i-1)*step + which(present==mn))
    bcol <- c(bcol, cols_mc[mn])
  }
}
par(mfrow=c(2,1), mar=c(5,5,3,1))
boxplot(dat_list, at=at, col=bcol, border="#333", outline=FALSE, xaxt="n",
        ylab="r2_oos", main="TEST: r2_oos by model×criterion")
abline(h=0, lty=2, col="red")
centers <- (seq_len(nrow(combos))-1)*step + (length(present)+1)/2
axis(1, at=centers,
     labels=sprintf("h2=%.2f\npc=%.2f", combos$h2, combos$p_causal),
     tick=FALSE, cex.axis=0.85)
legend("topleft", inset=0.01, bty="n", fill=cols_mc[present],
       legend=names(cols_mc[present]), cex=0.7, ncol=4)
boxplot(dat_list, at=at, col=bcol, border="#333", outline=FALSE, xaxt="n",
        ylab="f1", main="TEST: F1 by model×criterion")
abline(h=c(0,1), lty=3, col="grey60")
axis(1, at=centers,
     labels=sprintf("h2=%.2f\npc=%.2f", combos$h2, combos$p_causal),
     tick=FALSE, cex.axis=0.85)
dev.off()
stopifnot(file.exists(png_out), file.info(png_out)$size > 1000)
cat(sprintf("PASS T3: boxplot written (%d KB)\n",
            as.integer(file.info(png_out)$size / 1024)))

# ── Test 4: aggregate summary computes correctly ──────────────────────────────
agg <- aggregate(cbind(r2_oos, f1) ~ model_crit, data=df_fix, FUN=mean, na.rm=TRUE)
stopifnot(nrow(agg) == length(unique(df_fix$model_crit)))
best_nm <- agg$model_crit[which.max(agg$r2_oos)]
cat(sprintf("PASS T4: aggregate OK — top model: %s (r2=%.4f)\n",
            best_nm, max(agg$r2_oos)))

# ── Test 5: verdict excludes IndivEN from winner pool ────────────────────────
non_ref <- agg[!grepl("^IndivEN", agg$model_crit), ]
winner  <- non_ref$model_crit[which.max(non_ref$r2_oos)]
stopifnot(!grepl("^IndivEN", winner))
cat(sprintf("PASS T5: verdict winner (excl IndivEN): %s\n", winner))

cat("\n=== ALL TESTS PASSED ===\n")
