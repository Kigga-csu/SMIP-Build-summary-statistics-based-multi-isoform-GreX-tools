with open("smip_msusie.py", "r") as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if 'cmd = [' in line:
        pass
    new_lines.append(line)
