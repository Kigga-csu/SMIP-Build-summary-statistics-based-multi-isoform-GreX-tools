import re

with open("generate_isotwas_sim.R", "r") as f:
    content = f.read()

# Fix the simulateCorr function to guarantee positive definiteness
target = '''    simulateCorr <- function(dimension, low, high) {
        mat <- matrix(runif(dimension^2, low, high), nrow=dimension, ncol=dimension)
        diag(mat) <- 1
        tmt <- tcrossprod(mat)
        return(round(tmt/max(tmt), 3))
    }'''

replacement = '''    simulateCorr <- function(dimension, low, high) {
        mat <- matrix(runif(dimension^2, low, high), nrow=dimension, ncol=dimension)
        diag(mat) <- 1
        tmt <- tcrossprod(mat)
        tmt <- tmt / max(tmt)
        # Force positive definite by adding to diagonal
        diag(tmt) <- diag(tmt) + 0.1
        # Re-normalize diagonal to 1
        D <- diag(1 / sqrt(diag(tmt)))
        tmt <- D %*% tmt %*% D
        return(tmt)
    }'''

content = content.replace(target, replacement)

with open("generate_isotwas_sim.R", "w") as f:
    f.write(content)
