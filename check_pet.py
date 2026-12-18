"""
check_pet.py  -  look at how the PET DICOM series are laid out, so the PET loader can be written correctly.

Usage (PowerShell):   py check_pet.py disk_manifest.csv 2
(second argument = how many series to inspect per PET description folder, default 2)
Needs:  pip install pydicom
"""
import sys, csv, os, random
from collections import defaultdict
import pydicom

manifest = sys.argv[1] if len(sys.argv) > 1 else 'disk_manifest.csv'
per_desc = int(sys.argv[2]) if len(sys.argv) > 2 else 2

by_desc = defaultdict(list)
with open(manifest, newline='', encoding='utf-8-sig') as fh:
    for r in csv.DictReader(fh):
        if r['modality'] == 'PET' and r['fmt'] == 'dcm':
            by_desc[r['description']].append(r['series_path'])

random.seed(0)
for desc, paths in sorted(by_desc.items()):
    print('=' * 90)
    print(f'{desc}   ({len(paths)} series)')
    for sp in random.sample(paths, min(per_desc, len(paths))):
        files = sorted(f for f in os.listdir(sp) if f.lower().endswith('.dcm'))
        ds = pydicom.dcmread(os.path.join(sp, files[0]), force=True)          # includes pixel data header, not decoded
        last = pydicom.dcmread(os.path.join(sp, files[-1]), stop_before_pixels=True, force=True)
        g = lambda d, k: str(getattr(d, k, '?'))
        print(f'  {os.path.basename(os.path.dirname(os.path.dirname(sp)))} / {os.path.basename(sp)}: {len(files)} files')
        print('    rows x cols:', g(ds, 'Rows'), 'x', g(ds, 'Columns'), '| frames in file:', g(ds, 'NumberOfFrames'),
              '| bits:', g(ds, 'BitsAllocated'), '| pixel spacing:', g(ds, 'PixelSpacing'), '| slice thickness:', g(ds, 'SliceThickness'))
        print('    ImagePositionPatient first/last file:', g(ds, 'ImagePositionPatient'), g(last, 'ImagePositionPatient'))
        print('    rescale slope/intercept:', g(ds, 'RescaleSlope'), g(ds, 'RescaleIntercept'),
              '| units:', g(ds, 'Units'), '| series desc:', g(ds, 'SeriesDescription'))
        seq = getattr(ds, 'RadiopharmaceuticalInformationSequence', None)
        if seq:
            it = seq[0]
            print('    tracer:', g(it, 'Radiopharmaceutical'), '| dose:', g(it, 'RadionuclideTotalDose'), '| half-life:', g(it, 'RadionuclideHalfLife'))
        print('    instance numbers first/last:', g(ds, 'InstanceNumber'), g(last, 'InstanceNumber'),
              '| frame/phase info:', g(ds, 'NumberOfTimeSlices'), g(ds, 'NumberOfSlices'))