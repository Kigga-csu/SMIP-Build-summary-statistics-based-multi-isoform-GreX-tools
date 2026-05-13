with open("smip_msusie.py", "r") as f:
    content = f.read()

content = content.replace(
"""    fit_args <- list(
        z        = Z,
        R        = R,
        n        = n_sample,
        L        = L,
        max_iter = max_iter,
        tol      = tol
    )""",
"""    fit_args <- list(
        Z        = Z,
        R        = R,
        N        = n_sample,
        L        = L,
        max_iter = max_iter,
        tol      = tol
    )"""
)

# And fix pip_vec logic to define pip_vec safely outside fallback
content = content.replace(
"""        if ("pip" %in names(res)) {
            pip_vec <- res$pip
        } else if (requireNamespace("susieR", quietly = TRUE)) {
            tryCatch({
                pip_vec <- susieR::susie_get_pip(res)
            }, error = function(e) {})
        }""",
"""        if ("pip" %in% names(res)) {
            pip_vec <- res$pip
        } else if (requireNamespace("mvsusieR", quietly = TRUE)) {
            tryCatch({
                pip_vec <- mvsusieR::mvsusie_get_pip(res)
            }, error = function(e) {})
        }"""
)

# Fix the pip_vec reference in fallback which caused object not found
content = content.replace(
"""            pip_k <- susieR::susie_get_pip(res_k)
            if (!exists("pip_vec")) pip_vec <- rep(0, p)
            pip_vec <- 1 - (1 - pip_vec) * (1 - pip_k)
        }
    }""",
"""            pip_k <- susieR::susie_get_pip(res_k)
            pip_vec <- 1 - (1 - pip_vec) * (1 - pip_k)
        }
    }"""
)

content = content.replace(
"""write.csv(B, file = out_file, row.names = FALSE)
if (!exists("pip_vec")) pip_vec <- rep(0, p)
write.csv(data.frame(pip=pip_vec), file = out_pip_file, row.names = FALSE)""",
"""write.csv(B, file = out_file, row.names = FALSE)
if (!exists("pip_vec")) pip_vec <- rep(0, p)
write.csv(data.frame(pip=pip_vec), file = out_pip_file, row.names = FALSE)"""
)

with open("smip_msusie.py", "w") as f:
    f.write(content)
