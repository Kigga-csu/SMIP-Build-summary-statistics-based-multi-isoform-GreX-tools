with open("smip_msusie.py", "r") as f:
    content = f.read()

# Make sure init has pip_combined_
if "self.pip_combined_ = None" not in content:
    content = content.replace("self.verbose = verbose", "self.verbose = verbose\\n        self.pip_combined_ = None")

if "out_pip_path =" not in content:
    content = content.replace('out_path = os.path.join(tmp_dir, "B_out.csv")', 'out_path = os.path.join(tmp_dir, "B_out.csv")\\n            out_pip_path = os.path.join(tmp_dir, "pip_out.csv")')
    content = content.replace('out_path,\\n                str(n)', 'out_path,\\n                out_pip_path,\\n                str(n)')

if "pip_df = np.loadtxt" not in content:
    target = 'B_zscale = np.loadtxt(out_path, delimiter=",", skiprows=1)'
    replacement = '''if os.path.exists(out_pip_path):
                try:
                    pip_df = np.loadtxt(out_pip_path, delimiter=",", skiprows=1)
                    self.pip_combined_ = pip_df.ravel()
                except Exception as e:
                    if self.verbose: print(f"Failed to read PIP: {e}")
                    self.pip_combined_ = np.zeros(p)
            else:
                self.pip_combined_ = np.zeros(p)

            B_zscale = np.loadtxt(out_path, delimiter=",", skiprows=1)'''
    content = content.replace(target, replacement)

if "def get_pip" not in content:
    content += '''
    def get_pip(self, combined=True):
        if getattr(self, 'pip_combined_', None) is None:
            raise ValueError("Model not fitted.")
        return self.pip_combined_
'''

with open("smip_msusie.py", "w") as f:
    f.write(content)

