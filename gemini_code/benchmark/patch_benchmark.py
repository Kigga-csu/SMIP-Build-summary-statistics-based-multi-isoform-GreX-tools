with open("benchmark_sim_isotwas_pipeline.py", "r") as f:
    content = f.read()
content = content.replace("lambda_l2=0.05", "lambda_l2_grid=[0.1, 0.05, 0.01, 0.0]")
with open("benchmark_sim_isotwas_pipeline.py", "w") as f:
    f.write(content)
