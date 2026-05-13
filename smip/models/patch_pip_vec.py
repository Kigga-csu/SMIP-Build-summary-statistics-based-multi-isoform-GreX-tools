with open("smip_msusie.py", "r") as f:
    content = f.read()

# Fix fallback pip_vec initialization
target_fallback = 'for (k in seq_len(K)) {'
replacement_fallback = 'pip_vec <- rep(0, p)\\n    for (k in seq_len(K)) {'
if 'pip_vec <- rep(0, p)\\n    for (k in seq_len(K)) {' not in content:
    content = content.replace(target_fallback, replacement_fallback)

# Fix the fallback execution issue: "susie_get_pip" -> "susieR::susie_get_pip"
content = content.replace("pip_k <- susie_get_pip(res_k)", "pip_k <- susieR::susie_get_pip(res_k)")

with open("smip_msusie.py", "w") as f:
    f.write(content)
