# smipR.R — convenience loader: source all smipR modules
#
# Usage (from any working directory):
#   source("/path/to/smipR/smipR.R")

.smip_root <- local({
  # 1. when sourced: the ofile of any enclosing source() frame
  for (.i in rev(seq_len(sys.nframe()))) {
    .of <- sys.frame(.i)$ofile
    if (!is.null(.of))
      return(normalizePath(dirname(.of), mustWork = FALSE))
  }
  # 2. when run via Rscript: the --file= argument
  .ca <- commandArgs(FALSE)
  .m  <- grep("^--file=", .ca, value = TRUE)
  if (length(.m))
    return(normalizePath(dirname(sub("^--file=", "", .m[1])),
                          mustWork = FALSE))
  # 3. fallback: walk up from cwd until a dir containing R/utils.R
  .d <- normalizePath(getwd(), mustWork = FALSE)
  while (!file.exists(file.path(.d, "R", "utils.R")) &&
         dirname(.d) != .d) .d <- dirname(.d)
  .d
})

for (.f in c("utils.R", "simulation.R", "isotwas_simulation.R", "scoring.R",
             "pseudo_validation.R", "criterion_eval.R",
             "optim.R", "models.R", "grid_search.R", "benchmark.R")) {
  source(file.path(.smip_root, "R", .f))
}

rm(.smip_root, .f)
cat("smipR: all modules loaded.\n")
