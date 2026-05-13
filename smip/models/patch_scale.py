with open("smip_msusie.py", "r") as f:
    content = f.read()

# Fix the python side to NOT divide by sqrt(n)
content = content.replace("return b_zscale / np.sqrt(n)", "return b_zscale")

# Fix the fallback side to NOT multiply by sqrt(n)
content = content.replace("B[, k] <- cf_body * sqrt(n_sample)", "B[, k] <- cf_body")

with open("smip_msusie.py", "w") as f:
    f.write(content)
