"""Regenerate all figures. Run from the src/ directory."""
import subprocess, sys, os
os.makedirs('out', exist_ok=True)
for f in ['fig02','fig04','fig05','fig06','fig07','fig08','fig09','fig10','fig11','fig12','fig13']:
    print(f'--- {f} ---'); subprocess.run([sys.executable, f'{f}.py'], check=False)
print('done -> out/')
