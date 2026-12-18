"""
inspect_dataset.py  -  inventory of the ADNI download that is actually on disk.

Walks the folder, finds every image series (NIfTI files and DICOM series folders), reads the image headers,
attaches Group / Sex / Age from the clinical CSV (by subject id, age also by session date) and writes:

    disk_manifest.csv     one row per series on disk (this replaces the CSV as the source of truth for the files)
    dataset_report.txt    the same report that is printed to the console

Usage (PowerShell):
    py inspect_dataset.py --root "D:\\newDataset\\MRI PET Clinical_full\\ADNI" --csv "D:\\newDataset\\MRI_PET_Clinical_9_07_2026.csv"
Optional: pip install pydicom   (adds PET matrix size / tracer to the report)
"""
import os, re, csv, argparse
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
import pandas as pd
import nibabel as nib

try:
    import pydicom
except ImportError:
    pydicom = None

SUBJ_RE = re.compile(r'\d{3}_S_\d{4}')
DATE_RE = re.compile(r'^(\d{4}-\d{2}-\d{2})_\d{2}_\d{2}_\d{2}')
MOD_RE = re.compile(r'_(MR|PT)_')
MASK_KW = ('MASK', 'SEGMENTATION', 'HARP', 'EPI')

COLUMNS = ['subject', 'group', 'sex', 'age', 'age_baseline', 'date', 'description', 'modality', 'fmt', 'image_id',
           'n_files', 'is_mask', 'shape', 'orient', 'zooms', 'dtype', 'dcm_rows', 'dcm_cols', 'dcm_spacing',
           'dcm_slice_thickness', 'tracer', 'series_path', 'nii_path', 'layout_ok', 'header_ok']


def read_clinical(csv_path):
    subj, ses_age = {}, {}
    with open(csv_path, newline='', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            s = r['Subject'].strip()
            try:
                age = int(float(r['Age']))
            except ValueError:
                age = None
            info = subj.setdefault(s, {'group': r['Group'].strip().upper(), 'sex': r['Sex'].strip().upper(), 'age_min': None})
            if age is not None:
                info['age_min'] = age if info['age_min'] is None else min(info['age_min'], age)
            try:
                iso = datetime.strptime(r['Acq Date'].strip(), '%m/%d/%Y').date().isoformat()
                if age is not None:
                    ses_age[(s, iso)] = age
            except ValueError:
                pass
    return subj, ses_age


def nii_header(path):
    try:
        img = nib.load(path)   # lazy: reads only the header
        return dict(shape='x'.join(map(str, img.shape)), orient=''.join(nib.aff2axcodes(img.affine)),
                    zooms='x'.join(f'{z:.2f}' for z in img.header.get_zooms()[:3]),
                    dtype=str(img.get_data_dtype()), header_ok=1)
    except Exception:
        return dict(shape='', orient='', zooms='', dtype='', header_ok=0)


def dcm_header(path):
    if pydicom is None:
        return {}
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        seq = getattr(ds, 'RadiopharmaceuticalInformationSequence', None)
        tracer = str(getattr(seq[0], 'Radiopharmaceutical', '')) if seq else ''
        sp = getattr(ds, 'PixelSpacing', None)
        return dict(dcm_rows=getattr(ds, 'Rows', ''), dcm_cols=getattr(ds, 'Columns', ''),
                    dcm_spacing='x'.join(f'{float(v):.2f}' for v in sp) if sp else '',
                    dcm_slice_thickness=getattr(ds, 'SliceThickness', ''), tracer=tracer)
    except Exception:
        return {}


def scan_disk(root, subj_info, ses_age):
    rows = []
    n_dirs = 0
    for dirpath, dirnames, files in os.walk(root):
        if not files:
            continue
        n_dirs += 1
        if n_dirs % 500 == 0:
            print(f'  ...{n_dirs} folders scanned, {len(rows)} series so far')
        parts = re.split(r'[\\/]+', os.path.relpath(dirpath, root))
        m = SUBJ_RE.search(dirpath)
        subject = m.group(0) if m else ''
        desc = parts[-3] if len(parts) >= 4 else ''
        dm = DATE_RE.match(parts[-2]) if len(parts) >= 4 else None
        date = dm.group(1) if dm else ''
        image_id = parts[-1] if len(parts) >= 4 else ''
        layout_ok = int(len(parts) == 4 and dm is not None and bool(subject))
        info = subj_info.get(subject, {})
        base = dict(subject=subject, group=info.get('group', 'NA'), sex=info.get('sex', ''),
                    age=ses_age.get((subject, date), ''), age_baseline=info.get('age_min', '') or '',
                    date=date, description=desc, image_id=image_id, layout_ok=layout_ok,
                    is_mask=int(any(k in desc.upper() for k in MASK_KW)))
        nii = sorted(f for f in files if f.lower().endswith(('.nii', '.nii.gz')))
        dcm = sorted(f for f in files if f.lower().endswith('.dcm'))
        for f in nii:
            mm = MOD_RE.search(f)
            row = dict(base, modality={'MR': 'MRI', 'PT': 'PET'}.get(mm.group(1), 'UNK') if mm else 'UNK',
                       fmt='nii', n_files=1, series_path=dirpath, nii_path=os.path.join(dirpath, f))
            row.update(nii_header(row['nii_path']))
            rows.append(row)
        if dcm:
            mm = MOD_RE.search(dcm[0])
            row = dict(base, modality={'MR': 'MRI', 'PT': 'PET'}.get(mm.group(1), 'UNK') if mm else 'UNK',
                       fmt='dcm', n_files=len(dcm), series_path=dirpath, nii_path='')
            row.update(dcm_header(os.path.join(dirpath, dcm[0])))
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--csv', required=True, help='clinical csv (Subject, Group, Sex, Age, Acq Date ...)')
    ap.add_argument('--out', default='disk_manifest.csv')
    ap.add_argument('--report', default='dataset_report.txt')
    ap.add_argument('--pair_days', type=int, default=90, help='max days between an MRI and a PET session to count as a pair')
    a = ap.parse_args()

    lines = []

    def P(*x):
        s = ' '.join(str(i) for i in x)
        print(s)
        lines.append(s)

    subj_info, ses_age = read_clinical(a.csv)
    print(f'clinical csv: {len(subj_info)} subjects')
    print('scanning disk (header reads only, no image data is loaded)...')
    rows = scan_disk(a.root, subj_info, ses_age)
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = ''
    df = df[COLUMNS]
    df.to_csv(a.out, index=False, encoding='utf-8')

    P('=' * 70)
    P('DATASET REPORT  (root:', a.root, ')')
    P('=' * 70)
    P(f'series rows: {len(df)}   (NIfTI files + DICOM series folders)')
    P('\n-- modality x format --')
    P(df.groupby(['modality', 'fmt']).agg(series=('subject', 'size'), files=('n_files', 'sum')).to_string())
    P(f'\nfolders that do not follow <subject>/<description>/<date>/<imageid>: {(df.layout_ok == 0).sum()}')

    on_disk = set(df.subject) - {''}
    P(f'\n-- subjects --\non disk: {len(on_disk)}   in clinical csv: {len(subj_info)}   '
      f'on disk but not in csv: {len(on_disk - set(subj_info))}   in csv but not on disk: {len(set(subj_info) - on_disk)}')
    sub = df[df.subject != ''].groupby('subject').agg(group=('group', 'first'), sex=('sex', 'first'),
                                                       age_baseline=('age_baseline', 'first'))
    P('subjects per group:', sub.group.value_counts().to_dict())

    mri = df[(df.modality == 'MRI') & (df.fmt == 'nii')]
    mri_ok = mri[mri.is_mask == 0]
    pet = df[(df.modality == 'PET')]
    P(f'\n-- MRI NIfTI: {len(mri)} files, of which masks/segmentations: {int(mri.is_mask.sum())}, usable images: {len(mri_ok)} --')
    P(mri.groupby(['description', 'is_mask']).size().sort_values(ascending=False).head(25).to_string())

    P('\n-- NIfTI header combinations (shape | orientation | voxel size) --')
    combo = mri.groupby(['shape', 'orient', 'zooms']).size().sort_values(ascending=False).head(15)
    P(combo.to_string())
    P(f'distinct orientations: {sorted(mri.orient.unique().tolist())}   distinct shapes: {mri["shape"].nunique()}')
    if (mri.header_ok == 0).any():
        P(f'unreadable NIfTI headers: {(mri.header_ok == 0).sum()}')

    sess = mri_ok[mri_ok.date != ''].drop_duplicates(['subject', 'date'])
    per_subj = sess.groupby('subject').size()
    P(f'\n-- usable MRI sessions (one per subject+date) --\nsessions: {len(sess)}   subjects: {per_subj.size}   '
      f'sessions/subject: mean {per_subj.mean():.1f}, median {per_subj.median():.0f}, max {per_subj.max()}')
    P('sessions per group:', sess.group.value_counts().to_dict(), '  subjects per group:',
      sess.drop_duplicates('subject').group.value_counts().to_dict())

    P(f'\n-- PET series: {len(pet)} --')
    if len(pet):
        P(pet.groupby('description').agg(series=('subject', 'size'), median_slices=('n_files', 'median')).to_string())
        if pydicom is None:
            P('(pydicom not installed: no matrix size / tracer. pip install pydicom)')
        else:
            P(pet.groupby(['tracer', 'dcm_rows', 'dcm_cols']).size().sort_values(ascending=False).head(10).to_string())

    P('\n-- modality coverage per subject (usable MRI vs PET, on disk) --')
    has_mri = set(mri_ok.subject)
    has_pet = set(pet.subject)
    cov = pd.DataFrame({'subject': sorted(on_disk)})
    cov['group'] = cov.subject.map(sub.group)
    cov['MRI'] = cov.subject.isin(has_mri)
    cov['PET'] = cov.subject.isin(has_pet)
    P(pd.crosstab(cov.group, [cov.MRI, cov.PET]).to_string())

    P(f'\n-- MRI-PET pairs (same subject, dates within {a.pair_days} days) --')
    mri_dates = defaultdict(list)
    for s, d in zip(sess.subject, sess.date):
        mri_dates[s].append(datetime.fromisoformat(d))
    pairs, pair_rows = 0, []
    for s, d, g in pet[pet.date != ''].drop_duplicates(['subject', 'date'])[['subject', 'date', 'group']].itertuples(index=False):
        if s in mri_dates:
            gap = min(abs((datetime.fromisoformat(d) - m).days) for m in mri_dates[s])
            pair_rows.append((s, g, gap))
    pr = pd.DataFrame(pair_rows, columns=['subject', 'group', 'gap_days'])
    if len(pr):
        ok = pr[pr.gap_days <= a.pair_days]
        P(f'PET sessions with an MRI session at all: {len(pr)}   within {a.pair_days} days: {len(ok)}   '
          f'subjects: {ok.subject.nunique()}   per group (subjects): {ok.drop_duplicates("subject").group.value_counts().to_dict()}')
        P(f'gap days: median {pr.gap_days.median():.0f}, 90th pct {pr.gap_days.quantile(.9):.0f}')
    else:
        P('no MRI-PET pairs found')

    P('\n-- demographics of subjects on disk --')
    sub['age_baseline'] = pd.to_numeric(sub.age_baseline, errors='coerce')
    P(sub.groupby('group').age_baseline.describe().round(1).to_string())
    P(pd.crosstab(sub.group, sub.sex, normalize='index').round(2).to_string())
    P('(AD subjects are older and more often male than CN: age/sex alone carry some label signal, so a model that '
      'gets age/sex as input must be compared against an age/sex-only baseline)')

    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    P(f'\nwrote {a.out} and {a.report}')


if __name__ == '__main__':
    main()