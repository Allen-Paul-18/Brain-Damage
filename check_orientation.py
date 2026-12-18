"""
check_orientation.py  -  print shape / orientation / voxel size of a few NIfTI scans per description folder.

Usage (PowerShell):
    py check_orientation.py "D:\\newDataset\\MRI PET Clinical_full\\ADNI" 2
(second argument = how many files to print per description folder, default 2)
Only headers are read, so this takes seconds.
"""
import os, re, sys, random
from collections import Counter, defaultdict
import nibabel as nib

root = sys.argv[1] if len(sys.argv) > 1 else r'D:\newDataset\ADNI'
per_desc = int(sys.argv[2]) if len(sys.argv) > 2 else 2

by_desc = defaultdict(list)
for dirpath, _, files in os.walk(root):
    for f in files:
        if f.lower().endswith(('.nii', '.nii.gz')):
            parts = re.split(r'[\\/]+', os.path.relpath(dirpath, root))
            desc = parts[1] if len(parts) >= 2 else '?'
            by_desc[desc].append(os.path.join(dirpath, f))


def hdr(p):
    i = nib.load(p)
    return (str(i.shape), ''.join(nib.aff2axcodes(i.affine)),
            'x'.join(f'{z:.2f}' for z in i.header.get_zooms()[:3]), str(i.get_data_dtype()))


random.seed(0)
print(f'{sum(len(v) for v in by_desc.values())} NIfTI files in {len(by_desc)} description folders\n')
print(f'{"description":55s} {"shape":16s} {"axcodes":8s} {"zooms":18s} dtype   file')
for desc in sorted(by_desc):
    for p in random.sample(by_desc[desc], min(per_desc, len(by_desc[desc]))):
        s, o, z, d = hdr(p)
        print(f'{desc[:55]:55s} {s:16s} {o:8s} {z:18s} {d:7s} {os.path.basename(p)[:40]}')

print('\nAll files, grouped by (shape, axcodes, zooms):')
combos = Counter()
for paths in by_desc.values():
    for p in paths:
        try:
            s, o, z, _ = hdr(p)
            combos[(s, o, z)] += 1
        except Exception as e:
            combos[('UNREADABLE', str(e)[:30], '')] += 1
for (s, o, z), n in combos.most_common(20):
    print(f'{n:6d}  shape={s}  axcodes={o}  zooms={z}')
print('\ndistinct orientations:', sorted({k[1] for k in combos}))