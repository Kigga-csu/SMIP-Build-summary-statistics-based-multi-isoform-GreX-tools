with open("smip_susie_decoupled.py", "r") as f:
    content = f.read()

content = content.replace("from .smip_susie import SMIPSuSiE", "from .smip_msusie import SMIPMSuSiE")
content = content.replace(
"""        if self.verbose:
            print(f"Stage 1: Running UniSuSiE (L={self.L})...")
            
        self.msusie_ = SMIPSuSiE(
            n=self.n,
            L=self.L, 
            max_iter=self.max_iter,
            verbose=False # Keep internal quiet
        )""",
"""        if self.verbose:
            print(f"Stage 1: Running MvSuSiE (L={self.L})...")
            
        self.msusie_ = SMIPMSuSiE(
            L=self.L, 
            infinitesimal=self.infinitesimal, 
            max_iter=self.max_iter,
            verbose=False # Keep internal quiet
        )""")

with open("smip_susie_decoupled.py", "w") as f:
    f.write(content)
