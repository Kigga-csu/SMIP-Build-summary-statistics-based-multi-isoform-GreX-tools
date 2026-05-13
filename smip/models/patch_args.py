with open("smip_msusie.py", "r") as f:
    content = f.read()

content = content.replace(
"""args       <- commandArgs(trailingOnly = TRUE)
r_file     <- args[1]
z_file     <- args[2]
out_file   <- args[3]
n_sample   <- as.numeric(args[4])
L          <- as.integer(args[5])
max_iter   <- as.integer(args[6])
tol        <- as.numeric(args[7])
use_inf    <- as.logical(args[8])   # TRUE / FALSE""",
"""args       <- commandArgs(trailingOnly = TRUE)
r_file     <- args[1]
z_file     <- args[2]
out_file   <- args[3]
out_pip_file <- args[4]
n_sample   <- as.numeric(args[5])
L          <- as.integer(args[6])
max_iter   <- as.integer(args[7])
tol        <- as.numeric(args[8])
use_inf    <- as.logical(args[9])   # TRUE / FALSE"""
)

with open("smip_msusie.py", "w") as f:
    f.write(content)
