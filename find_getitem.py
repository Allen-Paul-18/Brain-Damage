with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the MultiModalDataset class and fix the __getitem__ method
# Look for the __getitem__ method in MultiModalDataset
insert_idx = None
for i, l in enumerate(lines):
    if 'class MultiModalDataset' in l:
        insert_idx = i
        break

print(f"MultiModalDataset starts at line {insert_idx}")

# Find the __getitem__ method in MultiModalDataset
getitem_idx = None
for i, l in enumerate(lines[insert_idx:], insert_idx):
    if 'def __getitem__' in l:
        getitem_idx = i
        break

print(f"__getitem__ at line {getitem_idx}")

# Read the current __getitem__ method to see how many lines
end_idx = None
for i, l in enumerate(lines[getitem_idx:], getitem_idx):
    if '    def ' in l and i != getitem_idx:
        end_idx = i
        break
if end_idx is None:
    end_idx = len(lines)

print(f"__getitem__ ends at line {end_idx}")

# Show the current method
for i, l in enumerate(lines[getitem_idx:end_idx], getitem_idx):
    print(f"{i}: {l.rstrip()}")