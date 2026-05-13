import re

with open("smip_msusie.py", "r") as f:
    content = f.read()

# 1. Update R template output part
content = content.replace(
    'cat(sprintf("[SMIP-MSuSiE] Scale check: max|B|=%.4f  max|Z|=%.4f  ratio=%.3f\\n",\n                    max(abs(B)), max(abs(Z)), max(abs(B)) / max(max(abs(Z)), 1e-10)))\n    } else {\n        cat("[SMIP-MSuSiE] mvsusie_rss() returned NULL — switching to univariate fallback\\n")\n        has_mvsusie <- FALSE\n    }\n}',
    '''cat(sprintf("[SMIP-MSuSiE] Scale check: max|B|=%.4f  max|Z|=%.4f  ratio=%.3f\\n",
                    max(abs(B)), max(abs(Z)), max(abs(B)) / max(max(abs(Z)), 1e-10)))
                    
        # Extract PIP
        pip_vec <- rep(0, p)
        if ("pip" %in% names(res)) {
            pip_vec <- res$pip
        } else if (requireNamespace("susieR", quietly = TRUE)) {
            tryCatch({
                pip_vec <- susieR::susie_get_pip(res)
            }, error = function(e) {})
        }
    } else {
        cat("[SMIP-MSuSiE] mvsusie_rss() returned NULL — switching to univariate fallback\\n")
        has_mvsusie <- FALSE
    }
}'''
)

content = content.replace(
    '        if (!is.null(res_k)) {\n            cf <- coef(res_k)\n            cf_body <- if (length(cf) == p + 1L) cf[-1L] else cf\n            B[, k] <- cf_body * sqrt(n_sample)\n        }\n    }\n    cat(sprintf("[SMIP-MSuSiE] Fallback done. Non-zero rows: %d / %d\\n",\n                sum(rowSums(B^2) > 0), p))\n}\n\n# ── write output (no row names so Python reads cleanly) ──────────────────────\nwrite.csv(B, file = out_file, row.names = FALSE)\ncat("[SMIP-MSuSiE] B written to", out_file, "\\n")\n"""',
    '''        if (!is.null(res_k)) {
            cf <- coef(res_k)
            cf_body <- if (length(cf) == p + 1L) cf[-1L] else cf
            B[, k] <- cf_body * sqrt(n_sample)
            
            pip_k <- susieR::susie_get_pip(res_k)
            if (!exists("pip_vec")) pip_vec <- rep(0, p)
            pip_vec <- 1 - (1 - pip_vec) * (1 - pip_k)
        }
    }
    cat(sprintf("[SMIP-MSuSiE] Fallback done. Non-zero rows: %d / %d\\n",
                sum(rowSums(B^2) > 0), p))
}

# ── write output (no row names so Python reads cleanly) ──────────────────────
write.csv(B, file = out_file, row.names = FALSE)
if (!exists("pip_vec")) pip_vec <- rep(0, p)
write.csv(data.frame(pip=pip_vec), file = out_pip_file, row.names = FALSE)
cat("[SMIP-MSuSiE] B written to", out_file, "\\n")
cat("[SMIP-MSuSiE] PIP written to", out_pip_file, "\\n")
"""'''
)

# 2. Update Python class
content = content.replace(
    'def __init__(self, L=10, max_iter=100, tol=1e-3, infinitesimal=False, verbose=False):\n        super().__init__()\n        self.L = L\n        self.max_iter = max_iter\n        self.tol = tol\n        self.infinitesimal = infinitesimal\n        self.verbose = verbose',
    '''def __init__(self, L=10, max_iter=100, tol=1e-3, infinitesimal=False, verbose=False):
        super().__init__()
        self.L = L
        self.max_iter = max_iter
        self.tol = tol
        self.infinitesimal = infinitesimal
        self.verbose = verbose
        self.pip_combined_ = None'''
)

content = content.replace(
    '            out_path = os.path.join(tmp_dir, "B_out.csv")\n            rscript = os.path.join(tmp_dir, "run_mvsusie.R")\n\n            # write inputs\n            np.savetxt(r_path, R_cor, delimiter=",")\n            np.savetxt(z_path, Z, delimiter=",")\n\n            with open(rscript, "w") as fh:\n                fh.write(_R_TEMPLATE)\n\n            cmd = [\n                "Rscript", "--vanilla", rscript,\n                r_path,\n                z_path,\n                out_path,\n                str(n),\n                str(self.L),\n                str(self.max_iter),\n                str(self.tol),\n                "TRUE" if self.infinitesimal else "FALSE",\n            ]',
    '''            out_path = os.path.join(tmp_dir, "B_out.csv")
            out_pip_path = os.path.join(tmp_dir, "pip_out.csv")
            rscript = os.path.join(tmp_dir, "run_mvsusie.R")

            # write inputs
            np.savetxt(r_path, R_cor, delimiter=",")
            np.savetxt(z_path, Z, delimiter=",")

            with open(rscript, "w") as fh:
                fh.write(_R_TEMPLATE)

            cmd = [
                "Rscript", "--vanilla", rscript,
                r_path,
                z_path,
                out_path,
                out_pip_path,
                str(n),
                str(self.L),
                str(self.max_iter),
                str(self.tol),
                "TRUE" if self.infinitesimal else "FALSE",
            ]'''
)

content = content.replace(
    '            if not os.path.exists(out_path):\n                raise FileNotFoundError(\n                    "MSuSiE output CSV not found. The Rscript likely failed silently."\n                )\n\n            B_zscale = np.loadtxt(out_path, delimiter=",", skiprows=1)\n            # handle case where K=1 and readtxt returns 1D\n            if B_zscale.ndim == 1:\n                B_zscale = B_zscale.reshape(-1, 1)\n\n            # Convert to C (Pearson-r) scale\n            self.B_ = self._from_zscale(B_zscale, n)\n            return self',
    '''            if not os.path.exists(out_path):
                raise FileNotFoundError(
                    "MSuSiE output CSV not found. The Rscript likely failed silently."
                )
                
            if os.path.exists(out_pip_path):
                try:
                    pip_df = np.loadtxt(out_pip_path, delimiter=",", skiprows=1)
                    self.pip_combined_ = pip_df.ravel()
                except Exception as e:
                    if self.verbose: print(f"Failed to read PIP: {e}")
                    self.pip_combined_ = np.zeros(p)
            else:
                self.pip_combined_ = np.zeros(p)

            B_zscale = np.loadtxt(out_path, delimiter=",", skiprows=1)
            # handle case where K=1 and readtxt returns 1D
            if B_zscale.ndim == 1:
                B_zscale = B_zscale.reshape(-1, 1)

            # Convert to C (Pearson-r) scale
            self.B_ = self._from_zscale(B_zscale, n)
            return self
            
    def get_pip(self, combined=True):
        if self.pip_combined_ is None:
            raise ValueError("Model not fitted.")
        return self.pip_combined_'''
)

with open("smip_msusie.py", "w") as f:
    f.write(content)

