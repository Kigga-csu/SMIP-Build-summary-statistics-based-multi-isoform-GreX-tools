with open("smip_msusie.py", "r") as f:
    content = f.read()

content = content.replace(
"""    fit_args <- list(
        Z        = Z,
        R        = R,
        N        = n_sample,
        L        = L,
        max_iter = max_iter,
        tol      = tol
    )""",
"""    prior <- create_mixture_prior(R = ncol(Z))
    fit_args <- list(
        Z        = Z,
        R        = R,
        N        = n_sample,
        L        = L,
        prior_variance = prior,
        max_iter = max_iter,
        tol      = tol
    )"""
)

with open("smip_msusie.py", "w") as f:
    f.write(content)
