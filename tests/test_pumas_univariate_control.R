# Pre-experiment helper tests. Convention: plain Rscript, stopifnot + PASS.
.find_root <- function() {
  d <- normalizePath(getwd())
  while (!file.exists(file.path(d, "smipR.R")) && dirname(d) != d) d <- dirname(d)
  d
}
root <- .find_root()
source(file.path(root, "benchmark", "pumas_univariate_control.R"))  # main-guarded: must NOT run experiment

# --- Task 1: config + lambda grids ---
cfgs <- puc_configs()
stopifnot(is.data.frame(cfgs))
stopifnot(nrow(cfgs) == 6L)                       # 3 h2 x 2 p_causal
stopifnot(setequal(unique(cfgs$h2), c(0.05, 0.01, 0.10)))
stopifnot(setequal(unique(cfgs$p_causal), c(0.01, 0.05)))
stopifnot(all(c("config","h2","p_causal") %in% names(cfgs)))

lg <- puc_lambda_grid()
stopifnot(is.list(lg), length(lg) == 24L)         # 6 L1 x 4 L2
stopifnot(all(vapply(lg, function(z) all(c("lambda_l1","lambda_l2") %in% names(z)), logical(1))))
stopifnot(setequal(unique(vapply(lg, `[[`, numeric(1), "lambda_l1")),
                   c(0.30,0.15,0.05,0.01,0.001,1e-4)))
stopifnot(setequal(unique(vapply(lg, `[[`, numeric(1), "lambda_l2")),
                   c(0,1e-3,1e-2,1e-1)))

# --- Task 2: train/test DGP ---
b <- puc_gen_train_test(h2 = 0.10, p_causal = 0.05, p = 300,
                        n_tr = 500, n_te = 500, seed = 42L)
stopifnot(all(c("R","C","S","B_true","X_tr","Y_tr","X_te","Y_te","n_tr") %in% names(b)))
stopifnot(dim(b$X_tr) == c(500, 300), length(b$Y_tr) == 500L)
stopifnot(dim(b$R) == c(300, 300))
stopifnot(dim(b$C) == c(300, 1))
stopifnot(dim(b$S) == c(1, 1))
stopifnot(ncol(b$B_true) == 1L, nrow(b$B_true) == 300L)
# expected #causal = floor(p_causal * p) = floor(0.05*300) = 15
stopifnot(sum(abs(b$B_true) > 1e-12) == 15L)
stopifnot(nrow(b$X_te) == 500L, ncol(b$X_te) == 300L)
stopifnot(length(b$Y_te) == 500L)
stopifnot(b$n_tr == 500L)
# determinism: same seed -> identical B_true
b2 <- puc_gen_train_test(0.10, 0.05, 300, 500, 500, seed = 42L)
stopifnot(identical(b$B_true, b2$B_true))

# --- Task 3: r2_oos ---
stopifnot(abs(puc_r2_oos(matrix(0, 300, 1), b$X_te, b$Y_te)) < 1e-8)  # zero model -> ~0
r2_true <- puc_r2_oos(b$B_true, b$X_te, b$Y_te)                       # truth -> positive
stopifnot(r2_true > 0, r2_true < 1.0)

# --- Task 4: single-lambda eval ---
ev <- puc_eval_one(b, list(lambda_l1 = 0.001, lambda_l2 = 1e-3),
                    strict_n_rep = 8L, strict_seed = 1L)
stopifnot(all(c("f1","r2_oos","strict_score","strict_score_std","df") %in% names(ev)))
stopifnot(is.finite(ev$f1), ev$f1 >= 0, ev$f1 <= 1)
stopifnot(is.finite(ev$r2_oos))
stopifnot(ev$df >= 0)
stopifnot(is.numeric(ev$strict_score), is.numeric(ev$strict_score_std))
# determinism: same strict_seed -> same scores (raw + std)
ev2 <- puc_eval_one(b, list(lambda_l1 = 0.001, lambda_l2 = 1e-3),
                     strict_n_rep = 8L, strict_seed = 1L)
stopifnot(identical(ev$strict_score, ev2$strict_score),
          identical(ev$strict_score_std, ev2$strict_score_std))

# --- Task 4b: individual-level 5CV (ideal reference) ---
iv <- puc_indiv_5cv(b$X_tr, b$Y_tr, puc_lambda_grid(), seed = 3L)
stopifnot(is.matrix(iv$B), dim(iv$B) == c(300, 1))
stopifnot(all(c("lambda_l1","lambda_l2") %in% names(iv$best)))
iv2 <- puc_indiv_5cv(b$X_tr, b$Y_tr, puc_lambda_grid(), seed = 3L)
stopifnot(identical(iv$B, iv2$B))                 # deterministic given seed

# --- Task 5: per-config correlation + verdict ---
# synthetic: 1 config, 2 reps, 5 lambdas. strict perfectly tracks r2_oos,
# perfectly anti-tracks f1.
mk <- function(rep) data.frame(
  config = 1L, rep = rep, lambda_idx = 1:5,
  f1 = c(5,4,3,2,1), r2_oos = c(1,2,3,4,5), strict_score = c(1,2,3,4,5))
df_syn <- rbind(mk(1L), mk(2L))
cc <- puc_corr_by_config(df_syn)
stopifnot(nrow(cc) == 1L)
stopifnot(abs(cc$rho_r2  - 1)  < 1e-9)            # strict vs r2_oos perfectly concordant
stopifnot(abs(cc$rho_f1  + 1)  < 1e-9)            # strict vs f1 perfectly reversed
stopifnot(abs(cc$tau_r2  - 1)  < 1e-9)
stopifnot(abs(cc$tau_f1  + 1)  < 1e-9)

v_pos <- puc_verdict(data.frame(tau_f1 = 0.5, tau_r2 = 0.5,
                                rho_f1 = 0.5, rho_r2 = 0.5))
stopifnot(grepl("extension", v_pos, ignore.case = TRUE))
v_neg <- puc_verdict(data.frame(tau_f1 = -0.4, tau_r2 = -0.4,
                                rho_f1 = -0.4, rho_r2 = -0.4))
stopifnot(grepl("regime|identifiab", v_neg, ignore.case = TRUE))

# --- Task 6: tiny end-to-end run (smoke) ---
res <- puc_run(n_rep = 2L, p = 120L, n_tr = 200L, n_te = 200L,
               strict_n_rep = 6L, base_seed = 7L)
stopifnot(is.data.frame(res))
need <- c("config","h2","p_causal","rep","lambda_idx",
          "lambda_l1","lambda_l2","df","f1","r2_oos","strict_score",
          "strict_score_std","r2_indiv","f1_indiv")
stopifnot(all(need %in% names(res)))
# 6 configs x 2 reps x 24 lambdas
stopifnot(nrow(res) == 6L * 2L * 24L)
summ <- puc_corr_by_config(res)
stopifnot(nrow(summ) == 6L)
stopifnot(is.character(puc_verdict(summ)))

# --- Task 6b: 4-model summary (requirement 4) ---
ms <- puc_summarize(res)
stopifnot(nrow(ms) == 6L * 2L)                    # one row per (config,rep)
stopifnot(all(c("r2_pumas_raw","f1_pumas_raw","r2_pumas_std","f1_pumas_std",
                "r2_oracle","f1_oracle","r2_indiv","f1_indiv") %in% names(ms)))
# oracle r2 must be the max over lambda within its (config,rep) group
g11 <- res[res$config == 1L & res$rep == 1L, ]
stopifnot(abs(ms$r2_oracle[ms$config == 1L & ms$rep == 1L] -
              max(g11$r2_oos)) < 1e-12)

# main-guard: sourcing this file must NOT have created output files yet
stopifnot(exists("puc_main"), is.function(puc_main))

cat("PASS ALL\n")
