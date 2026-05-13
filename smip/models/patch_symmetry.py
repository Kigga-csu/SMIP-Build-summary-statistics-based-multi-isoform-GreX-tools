with open("smip_msusie.py", "r") as f:
    content = f.read()

target = 'R <- as.matrix(read.csv(r_file, header = FALSE))'
replacement = 'R <- as.matrix(read.csv(r_file, header = FALSE))\\n    R <- (R + t(R)) / 2  # Force exact symmetry'

content = content.replace(target, replacement)

with open("smip_msusie.py", "w") as f:
    f.write(content)
