with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the imports section and add new imports
import_idx = None
for i, l in enumerate(lines):
    if 'import torch.nn.functional as F' in l:
        import_idx = i + 1
        break

print(f"Adding imports at line {import_idx}")

new_imports = '''import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

'''

lines.insert(import_idx, new_imports)

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')