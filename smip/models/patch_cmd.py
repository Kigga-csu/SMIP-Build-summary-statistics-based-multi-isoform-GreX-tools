import re

with open("smip_msusie.py", "r") as f:
    content = f.read()

content = content.replace('rscript  = os.path.join(tmpdir, "run_msusie.R")', 'rscript  = os.path.join(tmpdir, "run_msusie.R")\\n            pip_path = os.path.join(tmpdir, "pip.csv")')

target = '''            cmd = [
                "Rscript", "--vanilla", rscript,
                r_path,
                z_path,
                out_path,
                str(n),'''
                
replacement = '''            cmd = [
                "Rscript", "--vanilla", rscript,
                r_path,
                z_path,
                out_path,
                pip_path,
                str(n),'''

content = content.replace(target, replacement)

# also need to make sure args parsing in R is correct.
# Wait, let's check args parsing in _R_TEMPLATE
