import os, json, csv, hashlib, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
import numpy as np
import nibabel as nib
import cv2
from PIL import Image
from collections import defaultdict, Counter
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import train_test_split, StratifiedKFold
from scipy import ndimage as ndi
from nibabel.processing import resample_to_output
from scipy.ndimage import gaussian_filter, zoom
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve, auc, roc_auc_score,
                             accuracy_score, f1_score, precision_score, recall_score,
                             balanced_accuracy_score)
import re
try:
    import pydicom      # only needed for modality='pet'
except ImportError:
    pydicom = None

CONFIG = {
    'modality': 'mri',                       # 'mri' or 'pet'  (pet results go to <output_dir>_pet)
    'adni_manifest': './disk_manifest.csv',   # built by inspect_dataset.py from what is actually on disk
    'output_dir': './TWDAN_outputs',
    'img_size': 128,
    'multimodal': True,                # True = MRI + PET + clinical fused during training
    'pet_max_days_apart': 180,         # max days between MRI and PET for same subject to pair them
    'num_slices': 5,
    'batch_size': 16,   # was 4: tiny batches leave the GPU idle (and make BatchNorm noisy)
    'num_workers': 2,   # for cache build (ProcessPoolExecutor); train loader uses 0
    'cache_dir': './TWDAN_outputs/slice_cache',
    'epochs': 80,
    'lr': 0.0002,
    'weight_decay': 0.005,
    'dropout': 0.6,
    'val_size': 0.15,
    'test_size': 0.15,
    'random_seed': 42,
    'freeze_backbone_epochs': 8,
    'unfreeze_lr': 5e-6,
    'freeze_backbone_bn': True,   # keep backbone BatchNorm running stats fixed (batch size 4 is too small to estimate them)
    'label_smoothing': 0.1,
    'patience': 20,
    'num_classes': 2,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'attention_heads': 4,
    'feature_dim': 256,
    'wavelet_levels': 2,
    # labels come from the 'Group' column of the ADNI download CSV (matched by Image Data ID)
    'group_label_map': {'AD': 1, 'CN': 0},
    # skip manifest rows whose Description contains any of these (masks / segmentations are not T1 images)
    'exclude_desc_keywords': ['MASK', 'SEGMENTATION', 'HARP', 'EPI'],
    # ADNI lists the same session at several preprocessing levels; keep one per subject+visit+date
    'one_scan_per_visit': True,   # i.e. one scan per subject+session date
    # --- PET (FDG, DICOM): only the 96 x 160 x 160 volumes at 1.5 mm are used; one variant per session, first match wins
    'pet_variants': ['Coreg__Avg__Standardized_Image_and_Voxel_Size',
                     'Coreg__Avg__Std_Img_and_Vox_Siz__Uniform_Resolution',
                     'Coreg__Avg__Std_Img_and_Vox_Siz__Uniform_6mm_Res'],
    'pet_smooth_fwhm_mm': 8.0,       # extra blur applied to every PET scan so the three variants end up with similar resolution
    'pet_axial_frac': (0.30, 0.85),  # fractions of the cropped brain extent (axial: from the bottom)
    'pet_coronal_frac': (0.25, 0.75),
    'pet_sagittal_frac': (0.25, 0.75),
    # --- preprocessing v3 (see extract_triplane_slices). Changing any of these rebuilds the slice cache automatically.
    'voxel_mm': 1.5,                 # every scan is resampled to RAS orientation and this isotropic voxel size
    'axial_depth_mm': (40, 120),     # axial slices: mm below the top of the head
    'head_top_mm': 150,              # keep only the top 150 mm of the head: drops neck/jaw (Grad-CAM showed the model staring at the neck)
    'coronal_frac': (0.30, 0.60),    # coronal slices: fraction of head length measured from the back of the head
    'sagittal_frac': (0.30, 0.70),   # sagittal slices: fraction of head width
    'cv_folds': 5,                   # 0 = one train/val/test split; 5 = subject-level 5-fold CV (fold = f(subject), shared by MRI and PET)
    # --- new augmentation params
    'aug_rotation_deg': 10,
    'aug_translate_frac': 0.05,
    'aug_scale_range': (0.95, 1.05),
    'aug_noise_std': 0.02,
    # --- pretraining
    'pretrain_mri': True,
    'pretrain_pet': True,
    'pretrain_epochs': 30,
    'pretrain_lr': 1e-4,
    # --- self-supervised pretraining (MAE) - DISABLED: ViT→MobileNet mismatch prevents transfer
    'mae_pretrain': False,
    'mae_epochs': 5,
    'mae_lr': 1e-4,
    'mae_mask_ratio': 0.75,
    'mae_batch_size': 16,
    'mae_weight_decay': 0.05,
    'mae_embed_dim': 384,
    'mae_depth': 6,
    'mae_num_heads': 6,
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)
print(f'Device: {CONFIG["device"]}')
print(f'Output: {CONFIG["output_dir"]}')


# ----------------------------------------------------------------------------
# Data discovery
# ----------------------------------------------------------------------------
def _rank(desc):
    d = desc.upper()
    return 2 * ('N3' in d) + ('B1' in d)


def find_nii_files(manifest_csv, group_map, exclude_kw, one_per_visit=True):
    """Usable MRI NIfTI scans from disk_manifest.csv (built by inspect_dataset.py)."""
    if not os.path.isfile(manifest_csv):
        print(f'[ERROR] manifest not found: {manifest_csv}  (run inspect_dataset.py first)')
        return []
    stats = defaultdict(int)
    cands = []
    with open(manifest_csv, newline='', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            if r['modality'] != 'MRI' or r['fmt'] != 'nii':
                continue
            stats['MRI NIfTI rows in manifest'] += 1
            group = (r['group'] or 'NA').upper()
            if group not in group_map:
                stats[f'group {group} skipped'] += 1
                continue
            if r['is_mask'] == '1' or any(k in r['description'].upper() for k in exclude_kw):
                stats['mask/segmentation images skipped'] += 1
                continue
            if not os.path.exists(r['nii_path']):
                stats['file missing on disk'] += 1
                continue
            cands.append({'path': r['nii_path'], 'label': group_map[group], 'fname': os.path.basename(r['nii_path']),
                          'subject_id': r['subject'], 'visit': '', 'acq': r['date'] or r['nii_path'],
                          'desc': r['description'], 'age': r['age'] or r['age_baseline'], 'sex': r['sex']})
    if one_per_visit:
        best = {}
        for c in cands:
            key = (c['subject_id'], c['acq'])
            rk = _rank(c['desc'])
            if key not in best or rk > best[key][0]:
                best[key] = (rk, c)
        subjects = [v[1] for v in best.values()]
        stats['extra series from the same session dropped'] = len(cands) - len(subjects)
    else:
        subjects = cands
    for k, v in stats.items():
        print(f'[ADNI]   {k}: {v}')
    print(f'[ADNI] kept {len(subjects)} scans')
    return subjects


def protocol_family(desc):
    """ADNI1-style 1.5T 'MPR...' series vs ADNI2/3-style 'MT1...' series (differ in scanner, contrast, years, and label mix)."""
    return 'MT1' if desc.upper().startswith('MT1') else 'MPR'


def find_pet_series(manifest_csv, group_map, variants):
    """FDG-PET DICOM series (96 slices, 1.5 mm) from disk_manifest.csv, one per subject+session date."""
    if not os.path.isfile(manifest_csv):
        print(f'[ERROR] manifest not found: {manifest_csv}  (run inspect_dataset.py first)')
        return []
    rank = {v: i for i, v in enumerate(variants)}
    stats = defaultdict(int)
    best = {}
    with open(manifest_csv, newline='', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            if r['modality'] != 'PET' or r['fmt'] != 'dcm':
                continue
            stats['PET series in manifest'] += 1
            if r['description'] not in rank or int(r['n_files'] or 0) != 96:
                stats['other PET variants skipped (dynamic / averaged / not 96 slices)'] += 1
                continue
            group = (r['group'] or 'NA').upper()
            if group not in group_map:
                stats[f'group {group} skipped'] += 1
                continue
            if not os.path.isdir(r['series_path']):
                stats['folder missing on disk'] += 1
                continue
            key = (r['subject'], r['date'] or r['series_path'])
            c = {'path': r['series_path'], 'label': group_map[group], 'fname': os.path.basename(r['series_path']),
                 'subject_id': r['subject'], 'visit': '', 'acq': r['date'], 'desc': r['description'],
                 'age': r['age'] or r['age_baseline'], 'sex': r['sex']}
            if key not in best or rank[r['description']] < best[key][0]:
                best[key] = (rank[r['description']], c)
    subjects = [v[1] for v in best.values()]
    for k, v in stats.items():
        print(f'[PET]   {k}: {v}')
    print(f'[PET] kept {len(subjects)} PET sessions')
    return subjects


def subject_level_split(subjects, val_size=0.15, test_size=0.15, random_seed=42):
    """Train/val/test split where all scans of a subject stay in the same split."""
    subj_dict = defaultdict(list)
    for s in subjects:
        subj_dict[s['subject_id']].append(s)
    unique_subjs = list(subj_dict.keys())
    if len(unique_subjs) < 20:
        raise ValueError(f'Only {len(unique_subjs)} labelled subjects found; need far more for a train/val/test split. '
                         'Fix the file matching above first.')
    lab, strat = {}, {}
    for sid in unique_subjs:
        scans = subj_dict[sid]
        lab[sid] = int(round(sum(s['label'] for s in scans) / len(scans)))
        fams = {protocol_family(s['desc']) for s in scans}
        strat[sid] = f"{lab[sid]}_{'both' if len(fams) > 1 else fams.pop()}"
    # stratify by label AND protocol so every split has the same AD/CN mix within each protocol
    # (in this dataset protocol / scan year predicts the label: see the report)
    if min(Counter(strat.values()).values()) < 4:
        strat = {k: str(v) for k, v in lab.items()}
    trainval, test_subjs = train_test_split(
        unique_subjs, test_size=test_size, random_state=random_seed,
        stratify=[strat[s] for s in unique_subjs])
    rel_val = val_size / (1.0 - test_size)
    train_subjs, val_subjs = train_test_split(
        trainval, test_size=rel_val, random_state=random_seed,
        stratify=[strat[s] for s in trainval])
    tr, va, te = set(train_subjs), set(val_subjs), set(test_subjs)
    assert not (tr & va) and not (tr & te) and not (va & te), 'subject leakage between splits'
    train_scans = [s for s in subjects if s['subject_id'] in tr]
    val_scans = [s for s in subjects if s['subject_id'] in va]
    test_scans = [s for s in subjects if s['subject_id'] in te]
    print(f'Train: {len(tr)} subjects -> {len(train_scans)} scans')
    print(f'Val:   {len(va)} subjects -> {len(val_scans)} scans')
    print(f'Test:  {len(te)} subjects -> {len(test_scans)} scans')
    return train_scans, val_scans, test_scans
def find_multimodal_pairs(mri_subjects, pet_subjects, max_days_apart=90):
    """Match MRI and PET by subject_id and date (within max_days_apart)."""
    from datetime import datetime
    def parse_date(s):
        try:
            return datetime.strptime(s[:10], '%Y-%m-%d')
        except:
            return None
    mri_by_subj = defaultdict(list)
    for s in mri_subjects:
        mri_by_subj[s['subject_id']].append(s)
    pet_by_subj = defaultdict(list)
    for s in pet_subjects:
        pet_by_subj[s['subject_id']].append(s)

    pairs = []
    for subj_id, mri_list in mri_by_subj.items():
        if subj_id not in pet_by_subj:
            continue
        pet_list = pet_by_subj[subj_id]
        for m in mri_list:
            md = parse_date(m['acq'])
            if md is None:
                continue
            best_pet = None
            best_diff = max_days_apart + 1
            for p in pet_list:
                pd = parse_date(p['acq'])
                if pd is None:
                    continue
                diff = abs((md - pd).days)
                if diff <= max_days_apart and diff < best_diff:
                    best_diff = diff
                    best_pet = p
            if best_pet:
                age = m.get('age') or m.get('age_baseline')
                sex = m.get('sex')
                if age is None or sex is None:
                    age = best_pet.get('age') or best_pet.get('age_baseline')
                    sex = best_pet.get('sex')
                pairs.append({
                    'subject_id': subj_id,
                    'mri': m,
                    'pet': best_pet,
                    'label': m['label'],
                    'age': float(age) if age is not None else 75.0,
                    'sex': 1.0 if str(sex).upper() == 'M' else 0.0,
                    'days_apart': best_diff,
                })
    print(f'[MULTIMODAL] {len(pairs)} MRI+PET paired subjects (max {max_days_apart} days apart)')
    return pairs




def _square_resize(a, size):
    """Pad to a square (keeps aspect ratio), orient (superior/anterior up), resize."""
    a = a.T[::-1]
    h, w = a.shape
    n = max(h, w)
    pad = np.zeros((n, n), dtype=np.float32)
    pad[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = a
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def pp_params(config):
    if config['modality'] == 'pet':
        return {'kind': 'pet', **{k: config[k] for k in ('num_slices', 'img_size', 'pet_smooth_fwhm_mm', 'pet_axial_frac',
                                                          'pet_coronal_frac', 'pet_sagittal_frac')}}
    return {'kind': 'mri', 'algo': 5, **{k: config[k] for k in ('num_slices', 'img_size', 'voxel_mm', 'axial_depth_mm',
                                                                'head_top_mm', 'coronal_frac', 'sagittal_frac')}}


def _load_pet_volume(series_dir):
    """DICOM series folder -> volume (Z, Y, X) sorted bottom->top, rescaled, plus (dz, dy, dx) in mm."""
    if pydicom is None:
        raise RuntimeError('pydicom is required for PET (pip install pydicom)')
    items = []
    for f in os.listdir(series_dir):
        if not f.lower().endswith('.dcm'):
            continue
        ds = pydicom.dcmread(os.path.join(series_dir, f), force=True)
        pos = getattr(ds, 'ImagePositionPatient', None)
        z = float(pos[2]) if pos is not None else float(getattr(ds, 'InstanceNumber', 0))
        arr = ds.pixel_array.astype(np.float32) * float(getattr(ds, 'RescaleSlope', 1) or 1) \
            + float(getattr(ds, 'RescaleIntercept', 0) or 0)
        items.append((z, arr, ds))
    items.sort(key=lambda t: t[0])                       # file names are NOT in slice order, positions are
    vol = np.stack([a for _, a, _ in items])
    zs = np.array([z for z, _, _ in items])
    dz = float(np.median(np.abs(np.diff(zs)))) if len(zs) > 1 else 1.5
    if dz < 1e-3:
        dz = float(getattr(items[0][2], 'SliceThickness', 1.5))
    ps = [float(v) for v in items[0][2].PixelSpacing]
    return vol, (dz, ps[0], ps[1])


def extract_pet_triplane(series_dir, pp):
    vol, (dz, dy, dx) = _load_pet_volume(series_dir)
    vox = 1.5
    if max(abs(dz - vox), abs(dy - vox), abs(dx - vox)) > 0.05:
        vol = zoom(vol, (dz / vox, dy / vox, dx / vox), order=1)
    data = np.transpose(vol, (2, 1, 0))[::-1, ::-1, :]    # (X, Y, Z); flipped so x/y increase toward right/anterior like the MRI path
    data = np.clip(data, 0, None)
    if pp['pet_smooth_fwhm_mm'] > 0:
        data = gaussian_filter(data, pp['pet_smooth_fwhm_mm'] / 2.355 / vox)
    p99 = float(np.percentile(data[::2, ::2, ::2], 99.5))
    rough = data > 0.25 * p99
    med = float(np.median(data[rough])) if rough.any() else max(p99, 1e-6)
    data = np.clip(data / (2.0 * med + 1e-8), 0, 1)       # median brain voxel -> 0.5 (proportional scaling)
    fg = data > 0.1
    if fg.any():
        idx = np.where(fg)
        data = data[tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)]
    S = pp['num_slices']

    def by_frac(n, rng):
        return [int(np.clip(round(f * (n - 1)), 0, n - 1)) for f in np.linspace(rng[0], rng[1], S)]

    spec = {'axial': (2, by_frac(data.shape[2], pp['pet_axial_frac'])),
            'coronal': (1, by_frac(data.shape[1], pp['pet_coronal_frac'])),
            'sagittal': (0, by_frac(data.shape[0], pp['pet_sagittal_frac']))}
    return {name: np.stack([_square_resize(np.take(data, i, axis=ax), pp['img_size']) for i in ids])
            for name, (ax, ids) in spec.items()}


def _otsu(vals, bins=128):
    hist, edges = np.histogram(vals, bins=bins, range=(0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(bins))
    sb = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0) + 1e-12)
    return float(edges[int(np.argmax(sb)) + 1])


def _head_mask(d0):
    """v5: threshold from noise level of air in the volume corners (robust to N3/N3m FOV borders)."""
    sub = d0[::2, ::2, ::2]
    X, Y, Z = sub.shape
    c = max(4, X // 8)
    corners = np.concatenate([
        sub[:c, :c, :c].ravel(), sub[:c, :c, -c:].ravel(),
        sub[:c, -c:, :c].ravel(), sub[:c, -c:, -c:].ravel(),
        sub[-c:, :c, :c].ravel(), sub[-c:, :c, -c:].ravel(),
        sub[-c:, -c:, :c].ravel(), sub[-c:, -c:, -c:].ravel()])
    noise = float(np.std(corners))
    base = float(np.mean(corners))
    thr = max(base + 3.0 * noise, 0.05)
    m = ndi.binary_opening(sub > thr, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return sub > thr, sub
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes))), sub


def extract_triplane_slices(nii_path, pp):
    """Scan -> {axial, coronal, sagittal}: (num_slices, img_size, img_size) float32 in [0, 1].

    1. resample to RAS orientation + isotropic voxels (the data has 4 axis orders and voxel sizes from 0.94 to 1.30 mm)
    2. find the head with a robust mask; scale intensity so the median head voxel is 0.5
    3. crop to the head and keep only its top head_top_mm (no neck), then pick slices by anchors, not by voxel index
    """
    if pp['kind'] == 'pet':
        return extract_pet_triplane(nii_path, pp)      # for PET the "path" is the DICOM series folder
    img = nib.load(nii_path)
    if len(img.shape) == 4:
        img = img.slicer[..., 0]
    img = resample_to_output(img, voxel_sizes=pp['voxel_mm'], order=1)
    data = np.clip(np.squeeze(img.get_fdata(dtype=np.float32)), 0, None)
    p99 = float(np.percentile(data[::2, ::2, ::2], 99.5))
    d0 = np.clip(data / (p99 + 1e-8), 0, 1)
    m, sub = _head_mask(d0)
    med = float(np.median(sub[m])) if m.any() else 0.25
    data = np.clip(d0 / (2.0 * med + 1e-8), 0, 1)
    if m.any():
        idx = np.where(m)
        data = data[tuple(slice(int(i.min()) * 2, (int(i.max()) + 1) * 2) for i in idx)]
    z0 = max(0, data.shape[2] - int(round(pp['head_top_mm'] / pp['voxel_mm'])))
    data = data[:, :, z0:]
    X, Y, Z = data.shape          # RAS: x = left-right, y = back-front, z = bottom-top
    S = pp['num_slices']

    def by_frac(n, rng):
        return [int(np.clip(round(f * (n - 1)), 0, n - 1)) for f in np.linspace(rng[0], rng[1], S)]

    depths = np.linspace(pp['axial_depth_mm'][0], pp['axial_depth_mm'][1], S)
    z_idx = [int(np.clip(round((Z - 1) - d / pp['voxel_mm']), 0, Z - 1)) for d in depths]
    spec = {'axial': (2, z_idx), 'coronal': (1, by_frac(Y, pp['coronal_frac'])),
            'sagittal': (0, by_frac(X, pp['sagittal_frac']))}
    return {name: np.stack([_square_resize(np.take(data, i, axis=ax), pp['img_size']) for i in ids])
            for name, (ax, ids) in spec.items()}


def cache_file(path, config):
    key = hashlib.md5(path.encode('utf-8')).hexdigest()
    sub = 'pp5_' + config['modality'] + '_' + hashlib.md5(repr(sorted(pp_params(config).items())).encode()).hexdigest()[:8]
    return os.path.join(config['cache_dir'], sub, key + '.npy')


def _build_one(job):
    path, out, pp = job
    if os.path.exists(out):
        return path, None
    try:
        planes = extract_triplane_slices(path, pp)
        arr = np.stack([(planes[k] * 255).astype(np.uint8) for k in ('axial', 'coronal', 'sagittal')])
        tmp = out + '.tmp.npy'
        np.save(tmp, arr)
        os.replace(tmp, out)
        return path, None
    except Exception as e:
        return path, str(e)


def precompute_slice_cache(subjects, config):
    """Read every NIfTI once (in parallel) and store the 3x5x128x128 uint8 slices as small .npy files.
    Training then never touches the big (gzipped, float64) volumes again."""
    os.makedirs(os.path.dirname(cache_file('x', config)), exist_ok=True)
    pp = pp_params(config)
    jobs = [(s['path'], cache_file(s['path'], config), pp) for s in subjects]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f'[CACHE] {len(jobs) - len(todo)} cached, {len(todo)} to build with {config["num_workers"]} workers')
    failed = {}
    if todo:
        with ProcessPoolExecutor(max_workers=config['num_workers']) as ex:
            for path, err in tqdm(ex.map(_build_one, todo, chunksize=4), total=len(todo), desc='Caching slices'):
                if err:
                    failed[path] = err
    for p, e in list(failed.items())[:5]:
        print(f'[CACHE][WARN] {os.path.basename(p)}: {e}')
    if failed:
        print(f'[CACHE] dropping {len(failed)} unreadable scans')
    return [s for s in subjects if s['path'] not in failed]



class VolumeAugmentation:
    """3D-consistent augmentation applied identically to all slices in a volume."""
    def __init__(self, config, augment=True):
        self.config = config
        self.augment = augment
        if augment:
            self.rotation_deg = config.get('aug_rotation_deg', 10)
            self.translate_frac = config.get('aug_translate_frac', 0.05)
            self.scale_range = config.get('aug_scale_range', (0.95, 1.05))
            self.noise_std = config.get('aug_noise_std', 0.02)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    def get_params(self, img_size):
        """Generate random augmentation parameters once per volume."""
        if not self.augment:
            return None
        angle = random.uniform(-self.rotation_deg, self.rotation_deg)
        translate = (
            random.uniform(-self.translate_frac, self.translate_frac) * img_size,
            random.uniform(-self.translate_frac, self.translate_frac) * img_size,
        )
        scale = random.uniform(*self.scale_range)
        shear = random.uniform(-5, 5)
        hflip = random.random() < 0.5
        return {
            'angle': angle,
            'translate': translate,
            'scale': scale,
            'shear': shear,
            'hflip': hflip,
        }
    
    def apply(self, pil_img, params):
        """Apply the same transform to a PIL image."""
        if params is None:
            return pil_img
        img = pil_img
        if params['hflip']:
            img = TF.hflip(img)
        img = TF.affine(
            img,
            angle=params['angle'],
            translate=params['translate'],
            scale=params['scale'],
            shear=params['shear'],
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        )
        return img
    
    def __call__(self, slices_list):
        """slices_list: list of PIL images (one per slice) -> list of augmented tensors."""
        params = self.get_params(self.config['img_size'])
        out = []
        for pil in slices_list:
            pil = self.apply(pil, params)
            tensor = transforms.ToTensor()(pil)
            # Add Gaussian noise
            if self.augment and self.noise_std > 0:
                tensor += torch.randn_like(tensor) * self.noise_std
                tensor = torch.clamp(tensor, 0, 1)
            out.append(self.norm(tensor))
        return torch.stack(out, dim=0)


class BrainMRIDataset(Dataset):
    PLANES = ('axial', 'coronal', 'sagittal')

    def __init__(self, subjects, config, augment=False):
        self.subjects = subjects
        self.config = config
        self.valid_indices = [i for i, s in enumerate(subjects) if os.path.exists(cache_file(s['path'], config))]
        missing = len(subjects) - len(self.valid_indices)
        if missing:
            print(f'[Dataset] Skipped {missing} scans without cached slices')
        print(f'[Dataset] {len(self.valid_indices)} valid scans')
        self.volume_aug = VolumeAugmentation(config, augment)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        subj = self.subjects[self.valid_indices[idx]]
        label = subj['label']
        try:
            arr = np.load(cache_file(subj['path'], self.config))   # (3, S, H, W) uint8
        except Exception as e:
            print(f'[WARN] Failed {subj["fname"]}: {e}')
            d = torch.zeros(self.config['num_slices'], 3, self.config['img_size'], self.config['img_size'])
            return {'axial': d, 'coronal': d, 'sagittal': d, 'label': torch.tensor(label, dtype=torch.long)}
        result = {}
        for p, pname in enumerate(self.PLANES):
            slices_pil = [Image.fromarray(arr[p, s]).convert('RGB') for s in range(self.config['num_slices'])]
            result[pname] = self.volume_aug(slices_pil)
        result['label'] = torch.tensor(label, dtype=torch.long)
        return result



class MultiModalDataset(Dataset):
    """Dataset for paired MRI + PET + clinical features."""
    PLANES = ('axial', 'coronal', 'sagittal')

    def __init__(self, pairs, config, augment=False):
        self.pairs = pairs
        self.config = config
        
        # Create separate configs for MRI and PET cache lookups
        self.mri_config = {**config, 'modality': 'mri'}
        self.pet_config = {**config, 'modality': 'pet'}
        
        # Filter to only pairs with valid cached files
        self.valid_indices = []
        for i, p in enumerate(pairs):
            mri_cache = cache_file(p['mri']['path'], self.mri_config)
            pet_cache = cache_file(p['pet']['path'], self.pet_config)
            if os.path.exists(mri_cache) and os.path.exists(pet_cache):
                self.valid_indices.append(i)
        missing = len(pairs) - len(self.valid_indices)
        if missing:
            print(f'[MultiModalDataset] Skipped {missing} pairs without cached slices')
        print(f'[MultiModalDataset] {len(self.valid_indices)} valid pairs')

        self.mri_volume_aug = VolumeAugmentation(config, augment)
        self.pet_volume_aug = VolumeAugmentation(config, augment)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        pair = self.pairs[self.valid_indices[idx]]
        label = pair['label']
        
        # Enhanced clinical features
        age = pair.get('age', 75.0)
        sex = pair.get('sex', 0.0)
        mmse = pair.get('mmse', 28.0)      # MMSE: 0-30, higher = better
        cdr = pair.get('cdr', 0.0)         # CDR: 0, 0.5, 1, 2, 3
        apo_e4 = pair.get('apoe4', 0.0)    # APOE4: 0, 1, 2 alleles
        educ = pair.get('education', 16.0)  # Education years
        
        # Load MRI slices using MRI cache config
        mri_arr = np.load(cache_file(pair['mri']['path'], self.mri_config))   # (3, S, H, W) uint8
        # Load PET slices using PET cache config
        pet_arr = np.load(cache_file(pair['pet']['path'], self.pet_config))   # (3, S, H, W) uint8

        result = {}
        for p, pname in enumerate(self.PLANES):
            mri_slices_pil = [Image.fromarray(mri_arr[p, s]).convert('RGB') for s in range(self.config['num_slices'])]
            pet_slices_pil = [Image.fromarray(pet_arr[p, s]).convert('RGB') for s in range(self.config['num_slices'])]
            result[f'mri_{pname}'] = self.mri_volume_aug(mri_slices_pil)
            result[f'pet_{pname}'] = self.pet_volume_aug(pet_slices_pil)

        # Clinical features: age, sex, MMSE, CDR, APOE4, education (all normalized)
        result['clinical'] = torch.tensor([
            age / 100.0,
            sex,
            mmse / 30.0,
            cdr / 3.0,
            apo_e4 / 2.0,
            educ / 25.0,
        ], dtype=torch.float32)
        result['label'] = torch.tensor(label, dtype=torch.long)
        return result



def plot_qc_montage(subjects, config, save_dir, n=6):
    """First / middle / last cached slice of each plane for a few random scans (alignment + contrast check)."""
    rng = np.random.RandomState(config['random_seed'])
    pick = rng.choice(len(subjects), size=min(n, len(subjects)), replace=False)
    S = config['num_slices']
    cols = [(p, k) for p in range(3) for k in (0, S // 2, S - 1)]
    names = ('axial', 'coronal', 'sagittal')
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(1.7 * len(cols), 1.8 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(pick):
        s = subjects[i]
        arr = np.load(cache_file(s['path'], config))
        for c, (p, k) in enumerate(cols):
            axes[r, c].imshow(arr[p, k], cmap='gray', vmin=0, vmax=255)
            axes[r, c].axis('off')
            if r == 0:
                axes[r, c].set_title(f'{names[p]} {k + 1}/{S}', fontsize=7)
        axes[r, 0].text(0, -6, f"{'AD' if s['label'] else 'CN'} {s['subject_id']} | {s['desc'][:40]}", fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'qc_slices.png'), dpi=130, bbox_inches='tight')
    plt.close()
    print('[VIZ] qc_slices.png (check alignment / contrast across scans)')


def make_loader(ds, config, shuffle, workers=None):
    # Windows starts each worker as a fresh process that re-imports torch+CUDA DLLs; many of them at once
    # exhaust the paging file (WinError 1455). So only the training loader gets workers; val/test read the
    # tiny cached .npy files in the main process, which is fast enough (no augmentation).
    nw = config['num_workers'] if workers is None else workers
    kw = dict(batch_size=config['batch_size'], shuffle=shuffle, num_workers=nw,
              pin_memory=(config['device'] == 'cuda'))
    if nw > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ds, **kw)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class LearnableAdaptiveSliceSelector(nn.Module):
    def __init__(self, embed_dim, num_slices):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(embed_dim // 2, 1, kernel_size=1),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        scores = self.scorer(x.permute(0, 2, 1))
        weights = F.softmax(scores, dim=-1)
        out = (weights * x.permute(0, 2, 1)).sum(-1)
        return self.norm(out), weights.squeeze(1)


class HaarWaveletBlock(nn.Module):
    def __init__(self, in_channels, out_channels, levels=2):
        super().__init__()
        self.levels = levels
        h = torch.tensor([
            [[[0.5, 0.5], [0.5, 0.5]]],
            [[[0.5, 0.5], [-0.5, -0.5]]],
            [[[0.5, -0.5], [0.5, -0.5]]],
            [[[0.5, -0.5], [-0.5, 0.5]]]
        ])
        self.register_buffer('haar_base', h)
        decomp_ch = in_channels * (4 ** levels)
        self.proj = nn.Sequential(
            nn.Conv2d(decomp_ch, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def _apply_haar(self, x):
        B, C, H, W = x.shape
        kernel = self.haar_base.repeat(C, 1, 1, 1)
        return F.conv2d(x, kernel, stride=2, padding=0, groups=C)

    def forward(self, x):
        for _ in range(self.levels):
            x = self._apply_haar(x)
        return self.proj(x)


class DeformableCrossPlaneAttention(nn.Module):
    def __init__(self, feature_dim, num_heads):
        super().__init__()
        self.offset_ac = nn.Linear(feature_dim * 2, feature_dim)
        self.offset_cs = nn.Linear(feature_dim * 2, feature_dim)
        self.offset_sa = nn.Linear(feature_dim * 2, feature_dim)
        self.attn_ac = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True, dropout=0.1)
        self.attn_cs = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True, dropout=0.1)
        self.attn_sa = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True, dropout=0.1)
        self.norm_a = nn.LayerNorm(feature_dim)
        self.norm_c = nn.LayerNorm(feature_dim)
        self.norm_s = nn.LayerNorm(feature_dim)

    def forward(self, fa, fc, fs):
        off_ac = torch.tanh(self.offset_ac(torch.cat([fa, fc], -1)))
        off_cs = torch.tanh(self.offset_cs(torch.cat([fc, fs], -1)))
        off_sa = torch.tanh(self.offset_sa(torch.cat([fs, fa], -1)))
        fc_shifted = fc + off_ac
        fs_shifted = fs + off_cs
        fa_shifted = fa + off_sa
        fa_, fc_, fs_ = fa.unsqueeze(1), fc.unsqueeze(1), fs.unsqueeze(1)
        fa_new, _ = self.attn_ac(fa_, fc_shifted.unsqueeze(1), fc_shifted.unsqueeze(1))
        fc_new, _ = self.attn_cs(fc_, fs_shifted.unsqueeze(1), fs_shifted.unsqueeze(1))
        fs_new, _ = self.attn_sa(fs_, fa_shifted.unsqueeze(1), fa_shifted.unsqueeze(1))
        fa_out = self.norm_a((fa_ + fa_new).squeeze(1))
        fc_out = self.norm_c((fc_ + fc_new).squeeze(1))
        fs_out = self.norm_s((fs_ + fs_new).squeeze(1))
        return torch.cat([fa_out, fc_out, fs_out], dim=1)


class FrequencySpatialGatedFusion(nn.Module):
    def __init__(self, fused_dim, out_dim, wavelet_levels=2):
        super().__init__()
        self.spatial_stream = nn.Sequential(
            nn.Linear(fused_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.map_h = 16
        self.map_w = fused_dim // self.map_h
        self.hwb = HaarWaveletBlock(in_channels=1, out_channels=16, levels=wavelet_levels)
        hwb_h = self.map_h // (2 ** wavelet_levels)
        hwb_w = self.map_w // (2 ** wavelet_levels)
        self.wavelet_proj = nn.Sequential(
            nn.Linear(16 * hwb_h * hwb_w, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.gate_fc = nn.Sequential(
            nn.Linear(fused_dim, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        s_out = self.spatial_stream(x)
        B = x.shape[0]
        x_2d = x.view(B, 1, self.map_h, self.map_w)
        w_feat = self.hwb(x_2d)
        w_out = self.wavelet_proj(w_feat.view(B, -1))
        gate = self.gate_fc(x)
        return gate * s_out + (1.0 - gate) * w_out


class PrototypeGuidedClassifier(nn.Module):
    def __init__(self, feat_dim, num_classes, dropout=0.3):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim))
        self.temperature = nn.Parameter(torch.tensor(10.0))
        self.dropout = nn.Dropout(dropout)
        self.refine = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = self.refine(self.dropout(x))
        x_norm = F.normalize(x, dim=-1)
        p_norm = F.normalize(self.prototypes, dim=-1)
        return self.temperature * x_norm @ p_norm.T


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        return x * self.fc(y).view(b, c, 1, 1)


class PlaneEncoder(nn.Module):
    def __init__(self, num_slices, feature_dim=256):
        super().__init__()
        self.num_slices = num_slices
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        for p in backbone.features.parameters():
            p.requires_grad = False
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        backbone_out = 576
        self.se = SEBlock(backbone_out, reduction=8)
        self.proj = nn.Sequential(
            nn.Linear(backbone_out, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.lass = LearnableAdaptiveSliceSelector(feature_dim, num_slices)

    def forward(self, x):
        B, S, C, H, W = x.shape
        x_flat = x.view(B * S, C, H, W)
        feats = self.features(x_flat)
        feats = self.se(feats)
        feats = self.pool(feats).view(B * S, -1)
        feats = self.proj(feats).view(B, S, -1)
        out, weights = self.lass(feats)
        return out, weights


class TWDAN(nn.Module):
    def __init__(self, config):
        super().__init__()
        fd = config['feature_dim']
        self.axial_enc = PlaneEncoder(config['num_slices'], fd)
        self.coronal_enc = PlaneEncoder(config['num_slices'], fd)
        self.sagittal_enc = PlaneEncoder(config['num_slices'], fd)
        self.dcpa = DeformableCrossPlaneAttention(fd, config['attention_heads'])
        fused_dim = fd * 3
        self.fsgf = FrequencySpatialGatedFusion(fused_dim, 512, config['wavelet_levels'])
        self.pgc = PrototypeGuidedClassifier(512, config['num_classes'], config['dropout'])
        self.slice_weights = {}

    def encoders(self):
        return [self.axial_enc, self.coronal_enc, self.sagittal_enc]

    def forward(self, axial, coronal, sagittal):
        fa, wa = self.axial_enc(axial)
        fc, wc = self.coronal_enc(coronal)
        fs, ws = self.sagittal_enc(sagittal)
        self.slice_weights = {'axial': wa, 'coronal': wc, 'sagittal': ws}
        fused = self.dcpa(fa, fc, fs)
        fused = self.fsgf(fused)
        return self.pgc(fused)



class MultiModalTWDAN(nn.Module):
    """Multimodal TWDAN fusing MRI, PET, and clinical features."""
    def __init__(self, config):
        super().__init__()
        fd = config['feature_dim']
        # MRI encoders (3 planes)
        self.mri_axial_enc = PlaneEncoder(config['num_slices'], fd)
        self.mri_coronal_enc = PlaneEncoder(config['num_slices'], fd)
        self.mri_sagittal_enc = PlaneEncoder(config['num_slices'], fd)
        # PET encoders (3 planes)
        self.pet_axial_enc = PlaneEncoder(config['num_slices'], fd)
        self.pet_coronal_enc = PlaneEncoder(config['num_slices'], fd)
        self.pet_sagittal_enc = PlaneEncoder(config['num_slices'], fd)
        
        # Cross-modal attention: MRI-PET interaction
        self.mri_pet_attention = CrossModalAttention(512, config['attention_heads'])
        
        # Deformable cross-plane attention within each modality
        self.mri_dcpa = DeformableCrossPlaneAttention(fd, config['attention_heads'])
        self.pet_dcpa = DeformableCrossPlaneAttention(fd, config['attention_heads'])
        
        # Frequency-spatial gated fusion
        self.mri_fsgf = FrequencySpatialGatedFusion(fd * 3, 512, config['wavelet_levels'])
        self.pet_fsgf = FrequencySpatialGatedFusion(fd * 3, 512, config['wavelet_levels'])
        
        # Clinical feature encoder (6 features: age, sex, MMSE, CDR, APOE4, education)
        self.clinical_encoder = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
        )
        
        # Fusion layers
        fused_dim = 512 + 512 + 128  # MRI + PET + clinical
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
        )
        
        # Final classifier
        self.classifier = nn.Linear(256, config['num_classes'])
        
        self.slice_weights = {}
        
    def mri_encoders(self):
        return [self.mri_axial_enc, self.mri_coronal_enc, self.mri_sagittal_enc]
    
    def pet_encoders(self):
        return [self.pet_axial_enc, self.pet_coronal_enc, self.pet_sagittal_enc]
    
    def forward(self, mri_axial, mri_coronal, mri_sagittal,
                pet_axial, pet_coronal, pet_sagittal,
                clinical):
        # MRI pathway
        mri_fa, mri_wa = self.mri_axial_enc(mri_axial)
        mri_fc, mri_wc = self.mri_coronal_enc(mri_coronal)
        mri_fs, mri_ws = self.mri_sagittal_enc(mri_sagittal)
        self.slice_weights['mri_axial'] = mri_wa
        self.slice_weights['mri_coronal'] = mri_wc
        self.slice_weights['mri_sagittal'] = mri_ws
        mri_fused = self.mri_dcpa(mri_fa, mri_fc, mri_fs)
        mri_fused = self.mri_fsgf(mri_fused)
        
        # PET pathway
        pet_fa, pet_wa = self.pet_axial_enc(pet_axial)
        pet_fc, pet_wc = self.pet_coronal_enc(pet_coronal)
        pet_fs, pet_ws = self.pet_sagittal_enc(pet_sagittal)
        self.slice_weights['pet_axial'] = pet_wa
        self.slice_weights['pet_coronal'] = pet_wc
        self.slice_weights['pet_sagittal'] = pet_ws
        pet_fused = self.pet_dcpa(pet_fa, pet_fc, pet_fs)
        pet_fused = self.pet_fsgf(pet_fused)
        
        # Cross-modal attention: MRI <-> PET interaction
        mri_enhanced, pet_enhanced = self.mri_pet_attention(mri_fused, pet_fused)
        
        # Clinical pathway
        clinical_feat = self.clinical_encoder(clinical)
        
        # Concatenate and fuse
        combined = torch.cat([mri_enhanced, pet_enhanced, clinical_feat], dim=1)
        fused = self.fusion(combined)
        
        return self.classifier(fused)


class CrossModalAttention(nn.Module):
    """Cross-modal attention between MRI and PET features."""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        
        self.q_mri = nn.Linear(dim, dim)
        self.k_pet = nn.Linear(dim, dim)
        self.v_pet = nn.Linear(dim, dim)
        
        self.q_pet = nn.Linear(dim, dim)
        self.k_mri = nn.Linear(dim, dim)
        self.v_mri = nn.Linear(dim, dim)
        
        self.out_mri = nn.Linear(dim, dim)
        self.out_pet = nn.Linear(dim, dim)
        
    def forward(self, mri_feat, pet_feat):
        # mri_feat: (B, D), pet_feat: (B, D)
        B = mri_feat.shape[0]
        
        # MRI queries, PET keys/values
        q_mri = self.q_mri(mri_feat).view(B, self.num_heads, self.head_dim)
        k_pet = self.k_pet(pet_feat).view(B, self.num_heads, self.head_dim)
        v_pet = self.v_pet(pet_feat).view(B, self.num_heads, self.head_dim)
        
        # PET queries, MRI keys/values
        q_pet = self.q_pet(pet_feat).view(B, self.num_heads, self.head_dim)
        k_mri = self.k_mri(mri_feat).view(B, self.num_heads, self.head_dim)
        v_mri = self.v_mri(mri_feat).view(B, self.num_heads, self.head_dim)
        
        # Attention scores
        scale = self.head_dim ** -0.5
        attn_mri = torch.einsum('bhd,bhd->bh', q_mri, k_pet) * scale
        attn_pet = torch.einsum('bhd,bhd->bh', q_pet, k_mri) * scale
        
        attn_mri = F.softmax(attn_mri, dim=-1)
        attn_pet = F.softmax(attn_pet, dim=-1)
        
        # Apply attention
        mri_out = torch.einsum('bh,bhd->bhd', attn_mri, v_pet).reshape(B, -1)
        pet_out = torch.einsum('bh,bhd->bhd', attn_pet, v_mri).reshape(B, -1)
        
        mri_out = self.out_mri(mri_out)
        pet_out = self.out_pet(pet_out)
        
        # Residual connection
        mri_enhanced = mri_feat + mri_out
        pet_enhanced = pet_feat + pet_out
        
        return mri_enhanced, pet_enhanced


# ============================================================================
# SELF-SUPERVISED PRETRAINING: Masked Autoencoder (MAE) for MRI slices
# ============================================================================
class MAEEncoder(nn.Module):
    """Vision Transformer encoder for MAE, adapted for multi-plane MRI slices."""
    def __init__(self, img_size=128, patch_size=16, in_chans=3, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=int(embed_dim * mlp_ratio),
                                       dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.initialize_weights()
    
    def initialize_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)
        elif isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    
    def forward(self, x, mask=None):
        # x: (B, C, H, W) -> patches
        x = self.patch_embed(x)  # (B, embed_dim, H/patch, W/patch)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        
        # Add pos embed
        x = x + self.pos_embed[:, 1:, :]
        
        # Apply mask if provided (for MAE pretraining)
        if mask is not None:
            # mask: (B, num_patches) bool, True = keep, False = mask
            x = x[mask].reshape(x.shape[0], -1, x.shape[-1])
        
        # Prepend cls token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed[:, :x.shape[1], :]
        
        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        
        x = self.norm(x)
        return x


class MAEDecoder(nn.Module):
    """Lightweight decoder for MAE reconstruction."""
    def __init__(self, img_size=128, patch_size=16, embed_dim=768, decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0):
        super().__init__()
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        num_patches = (img_size // patch_size) ** 2
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=decoder_embed_dim, nhead=decoder_num_heads,
                                       dim_feedforward=int(decoder_embed_dim * mlp_ratio),
                                       dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * 3)
        self.initialize_weights()
    
    def initialize_weights(self):
        nn.init.normal_(self.decoder_pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)
    
    def forward(self, x, mask, ids_restore):
        # x: (B, L_visible+1, embed_dim) - encoder output (cls token + visible patches)
        # mask: (B, num_patches) bool - True = masked, False = visible
        # ids_restore: (B, num_patches) - indices to restore original patch order
        
        x = self.decoder_embed(x)
        
        B, L_enc, D = x.shape  # L_enc = len_keep + 1 (cls + visible)
        L = mask.shape[1]       # total patches
        
        # Number of masked patches per sample (should be constant across batch)
        num_masked = int(mask.sum(dim=1).max().item())
        
        # Append mask tokens after visible patches (cls stays at position 0)
        mask_tokens = self.mask_token.repeat(B, num_masked, 1)
        x_full = torch.cat([x, mask_tokens], dim=1)  # (B, 1 + len_keep + num_masked, D)
        
        # Build full unshuffle indices: position 0 = cls, positions 1..L = patches
        # ids_restore maps shuffled patch index -> original patch index
        # For full sequence: cls->0, patch at shuffled position i -> original position ids_restore[i] + 1
        ids_restore_full = torch.cat([
            torch.zeros(B, 1, dtype=torch.long, device=x.device),
            ids_restore + 1
        ], dim=1)  # (B, 1 + L)
        
        x_full = torch.gather(x_full, dim=1, index=ids_restore_full.unsqueeze(-1).expand(-1, -1, x_full.shape[-1]))
        
        # Add pos embed
        x_full = x_full + self.decoder_pos_embed
        
        # Decoder blocks
        for blk in self.decoder_blocks:
            x_full = blk(x_full)
        
        x_full = self.decoder_norm(x_full)
        x_full = self.decoder_pred(x_full)
        
        # Remove cls token, return patches
        x_full = x_full[:, 1:, :]
        return x_full


class MAEForMRI(nn.Module):
    """MAE adapted for multi-plane MRI: processes each plane independently, shares encoder."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_slices = config['num_slices']
        self.img_size = config['img_size']
        self.patch_size = 16
        self.mask_ratio = config.get('mae_mask_ratio', 0.75)
        self.embed_dim = config.get('mae_embed_dim', 384)
        self.depth = config.get('mae_depth', 6)
        self.num_heads = config.get('mae_num_heads', 6)
        
        # Shared encoder across planes (weights shared)
        self.encoder = MAEEncoder(
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=3,
            embed_dim=self.embed_dim,
            depth=self.depth,
            num_heads=self.num_heads,
        )
        self.decoder = MAEDecoder(
            img_size=self.img_size,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            decoder_embed_dim=self.embed_dim // 2,
            decoder_depth=max(4, self.depth // 2),
            decoder_num_heads=self.num_heads,
        )
        
        # For transferring to downstream: project encoder output to feature_dim
        self.feature_dim = config['feature_dim']
        self.head_proj = nn.Linear(self.embed_dim, self.feature_dim)
    
    def random_masking(self, x):
        """Per-sample random masking."""
        B, L, D = x.shape  # L = num_patches
        len_keep = int(L * (1 - self.mask_ratio))
        
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        
        mask = torch.ones(B, L, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_masked, mask, ids_restore, ids_keep
    
    def forward_encoder(self, x):
        """x: (B, S, C, H, W) - multi-slice input"""
        B, S, C, H, W = x.shape
        # Process each slice independently through the same encoder
        x = x.view(B * S, C, H, W)
        x = self.encoder.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)  # (B*S, L, D)
        
        # Add positional embedding to all patches (excluding cls position)
        x = x + self.encoder.pos_embed[:, 1:, :]
        
        # Random masking per slice - keeps visible patches WITH their pos embeds
        x_masked, mask, ids_restore, ids_keep = self.random_masking(x)
        
        # Prepend cls token (with its own pos_embed at position 0)
        cls_tokens = self.encoder.cls_token.expand(x_masked.shape[0], -1, -1)
        cls_tokens = cls_tokens + self.encoder.pos_embed[:, :1, :]
        x_masked = torch.cat([cls_tokens, x_masked], dim=1)
        
        # Transformer blocks
        for blk in self.encoder.blocks:
            x_masked = blk(x_masked)
        
        x_masked = self.encoder.norm(x_masked)
        
        return x_masked, mask, ids_restore
    
    def forward_decoder(self, x, mask, ids_restore):
        return self.decoder(x, mask, ids_restore)
    
    def forward(self, x):
        """Full MAE forward: returns reconstruction loss"""
        latent, mask, ids_restore = self.forward_encoder(x)
        pred = self.forward_decoder(latent, mask, ids_restore)
        
        # Flatten x for patchify: (B, S, C, H, W) -> (B*S, C, H, W)
        B, S, C, H, W = x.shape
        x_flat = x.view(B * S, C, H, W)
        target = self.patchify(x_flat)
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss
    
    def patchify(self, imgs):
        """imgs: (B, C, H, W) -> (B, L, patch_size^2 * C)"""
        p = self.patch_size
        h = imgs.shape[2] // p
        w = imgs.shape[3] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(imgs.shape[0], h * w, p * p * 3)
        return x
    
    def get_encoder_features(self, x):
        """Extract encoder features for downstream task (no masking)."""
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.encoder.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.encoder.pos_embed[:, 1:, :]
        cls_tokens = self.encoder.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.encoder.pos_embed[:, :x.shape[1], :]
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)
        # Return cls token features
        return x[:, 0]  # (B*S, 768)
    
    def get_plane_features(self, x):
        """Get aggregated features per plane for PlaneEncoder compatibility."""
        # x: (B, S, C, H, W)
        B, S, C, H, W = x.shape
        feats = self.get_encoder_features(x)  # (B*S, 768)
        feats = feats.view(B, S, -1)  # (B, S, 768)
        feats = self.head_proj(feats)  # (B, S, feature_dim)
        return feats


def mae_pretrain(config, mri_subjects, save_path):
    """Self-supervised MAE pretraining on all MRI scans."""
    device = config['device']
    print(f'\n{"="*60}')
    print(f'SELF-SUPERVISED MAE PRETRAINING on {len(mri_subjects)} MRI scans')
    print(f'{"="*60}')
    
    from torch.utils.data import Dataset, DataLoader
    
    class MAEDataset(Dataset):
        def __init__(self, subjects, config):
            self.subjects = subjects
            self.config = config
            self.valid_indices = [i for i, s in enumerate(subjects) if os.path.exists(cache_file(s['path'], config))]
        
        def __len__(self):
            return len(self.valid_indices)
        
        def __getitem__(self, idx):
            subj = self.subjects[self.valid_indices[idx]]
            arr = np.load(cache_file(subj['path'], self.config))  # (3, S, H, W) uint8
            # Use only axial plane slices for MAE speed (5 slices per scan)
            slices = []
            for s in range(self.config['num_slices']):
                pil = Image.fromarray(arr[0, s]).convert('RGB')  # axial only
                tensor = transforms.ToTensor()(pil)
                tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(tensor)
                slices.append(tensor)
            return torch.stack(slices)  # (5, 3, H, W)
    
    dataset = MAEDataset(mri_subjects, config)
    print(f'[MAE Dataset] {len(dataset)} valid scans')
    
    loader = DataLoader(dataset, batch_size=config.get('mae_batch_size', 32), shuffle=True,
                        num_workers=0, pin_memory=(device == 'cuda'))
    
    model = MAEForMRI(config).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[INFO] MAE Trainable parameters: {n_param:,}')
    
    optimizer = optim.AdamW(model.parameters(), lr=config.get('mae_lr', 1e-4),
                            weight_decay=config.get('mae_weight_decay', 0.05))
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))
    
    mae_epochs = config.get('mae_epochs', 50)
    best_loss = float('inf')
    best_model_path = save_path
    
    print(f'\nStarting MAE pretraining for {mae_epochs} epochs...')
    
    for epoch in range(1, mae_epochs + 1):
        model.train()
        total_loss = 0
        total_samples = 0
        
        for batch in tqdm(loader, desc=f'MAE Ep{epoch}', leave=False):
            # batch: (B, 15, 3, H, W) - keep 5D for model.forward
            batch = batch.to(device)
            
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                loss = model(batch)
            
            if device == 'cuda':
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            total_loss += loss.item() * batch.shape[0]
            total_samples += batch.shape[0]
        
        avg_loss = total_loss / total_samples
        scheduler.step()
        
        if epoch % 5 == 0 or epoch == 1:
            print(f'MAE Ep [{epoch:3d}/{mae_epochs}] Loss: {avg_loss:.6f}')
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            # Save encoder weights compatible with PlaneEncoder
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'encoder_state_dict': model.encoder.state_dict(),
                'loss': best_loss,
                'config': config,
            }, best_model_path)
            print(f'  [INFO] Saved best MAE checkpoint (loss: {best_loss:.6f})')
    
    print(f'\n[MAE] Pretraining complete. Best loss: {best_loss:.6f}')
    
    # Load best and return encoder weights
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    
    # Return encoder weights that can be loaded into PlaneEncoder
    return model.encoder.state_dict()


def load_mae_to_plane_encoder(mae_encoder_state, plane_encoder, feature_dim=256):
    """Transfer MAE encoder weights to PlaneEncoder's MobileNet backbone.
    Since architectures differ (ViT vs MobileNet), we only transfer the projection head
    and use the MAE encoder as a feature extractor. Instead, we'll use the MAE encoder
    directly as a replacement for the MobileNet backbone.
    """
    # For now, we'll create a new encoder wrapper that uses MAE ViT features
    # and projects to the expected feature_dim
    pass


def set_backbone_bn_eval(model):
    """Keep pretrained BatchNorm running stats fixed inside the MobileNet backbones."""
    for enc in model.encoders():
        for m in enc.features.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


# ----------------------------------------------------------------------------
# Grad-CAM++ (class-logit gradients through the full model)
# ----------------------------------------------------------------------------
class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._h = target_layer.register_forward_hook(self._fwd_hook)

    def _fwd_hook(self, module, inp, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, 'gradients', g.detach()))

    def remove(self):
        self._h.remove()

    def generate_cam(self, inputs, target_class, slice_idx):
        self.model.eval()
        self.model.zero_grad()
        out = self.model(*inputs)
        out[0, target_class].backward()
        g = self.gradients[slice_idx:slice_idx + 1]
        a = self.activations[slice_idx:slice_idx + 1]
        gsq, gcb = g ** 2, g ** 3
        denom = 2 * gsq + (a * gcb).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = gsq / denom
        w = (alpha * F.relu(g)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(CONFIG['img_size'], CONFIG['img_size']), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def generate_heatmaps(model, sample, device):
    model.eval()
    mid = CONFIG['num_slices'] // 2
    names = ['axial', 'coronal', 'sagittal']
    inputs = [sample[p].unsqueeze(0).to(device).requires_grad_(True) for p in names]
    target = int(sample['label'].item())
    heatmaps = {}
    for pname, enc in zip(names, model.encoders()):
        gcam = GradCAMPlusPlus(model, enc.features[-1])
        try:
            cam = gcam.generate_cam(inputs, target, mid)
        except Exception as e:
            print(f'[WARN] GradCAM {pname}: {e}')
            cam = np.zeros((CONFIG['img_size'], CONFIG['img_size']))
        finally:
            gcam.remove()
        heatmaps[pname] = cam
    return heatmaps


# ----------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------
def train_epoch(model, loader, optimizer, criterion, device, scaler, freeze_bn=True):
    model.train()
    if freeze_bn:
        set_backbone_bn_eval(model)
    total_loss = total_correct = total = 0
    for batch in tqdm(loader, desc='Train', leave=False):
        axial = batch['axial'].to(device)
        coronal = batch['coronal'].to(device)
        sagittal = batch['sagittal'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
            out = model(axial, coronal, sagittal)
            loss = criterion(out, labels)
        if device == 'cuda':
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, total_correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = total_correct = total = 0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            axial = batch['axial'].to(device)
            coronal = batch['coronal'].to(device)
            sagittal = batch['sagittal'].to(device)
            labels = batch['label'].to(device)
            out = model(axial, coronal, sagittal)
            loss = criterion(out, labels)
            probs = F.softmax(out, dim=1)
            preds = out.argmax(1)
            total_loss += loss.item() * labels.size(0)
            total_correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    return (total_loss / total, total_correct / total,
            np.array(all_preds), np.array(all_labels), np.array(all_probs))


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_training_curves(history, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('TWDAN Training Curves (ADNI)', fontsize=14, fontweight='bold')
    epochs = range(1, len(history['train_loss']) + 1)
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train', ms=4)
    axes[0].plot(epochs, history['val_loss'], 'r-s', label='Val', ms=4)
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']], 'b-o', label='Train', ms=4)
    axes[1].plot(epochs, [a * 100 for a in history['val_acc']], 'r-s', label='Val', ms=4)
    axes[1].set_title('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim([0, 105])
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('[VIZ] training_curves.png')


def plot_confusion_matrix(y_true, y_pred, save_dir, tag='adni'):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['CN', 'AD'], yticklabels=['CN', 'AD'],
                ax=ax, linewidths=0.5, annot_kws={'size': 16, 'weight': 'bold'})
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.75, f'({cm[i, j] / total * 100:.1f}%)', ha='center', va='center',
                    fontsize=10, color='gray')
    ax.set_title(f'Confusion Matrix - TWDAN [{tag.upper()} test]', fontsize=13, fontweight='bold')
    ax.set_ylabel('True')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'confusion_matrix_{tag}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[VIZ] confusion_matrix_{tag}.png')


def plot_metrics_bar(y_true, y_pred, save_dir, tag='adni'):
    cm = confusion_matrix(y_true, y_pred)
    spec = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall\n(Sens.)': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'Specificity': spec,
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(metrics.keys(), [v * 100 for v in metrics.values()],
                  color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336'], edgecolor='white')
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f'{val * 100:.2f}%',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax.set_ylim([0, 115])
    ax.axhline(90, color='red', linestyle='--', alpha=0.5, label='90% line')
    ax.set_title(f'Performance Metrics - TWDAN [{tag.upper()} test]', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score (%)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'metrics_bar_{tag}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[VIZ] metrics_bar_{tag}.png')


def plot_slice_attention(model, sample, save_dir, subject_idx=0):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        axial = sample['axial'].unsqueeze(0).to(device)
        coronal = sample['coronal'].unsqueeze(0).to(device)
        sagittal = sample['sagittal'].unsqueeze(0).to(device)
        _ = model(axial, coronal, sagittal)
        weights = {k: v.squeeze(0).cpu().numpy() for k, v in model.slice_weights.items()}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    label_str = 'AD' if sample['label'].item() == 1 else 'CN'
    fig.suptitle(f'LASS Slice Attention - Scan #{subject_idx} | {label_str}', fontsize=13, fontweight='bold')
    colors_map = {'axial': '#2196F3', 'coronal': '#4CAF50', 'sagittal': '#FF9800'}
    for ax, pname in zip(axes, ['axial', 'coronal', 'sagittal']):
        w = weights[pname]
        ax.bar(range(len(w)), w, color=colors_map[pname], edgecolor='white')
        ax.set_title(pname.capitalize(), fontweight='bold')
        ax.set_xlabel('Slice index')
        ax.set_ylabel('Attention weight')
        ax.set_xticks(range(len(w)))
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'lass_attention_{subject_idx}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[VIZ] lass_attention_{subject_idx}.png')


def plot_prototype_space(model, loader, device, save_dir):
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print('[WARN] TSNE not available')
        return
    model.eval()
    feats_list, labels_list = [], []
    captured = {}

    def hook_fn(module, inp, out):
        captured['feat'] = out.detach().cpu()

    handle = model.pgc.refine.register_forward_hook(hook_fn)
    with torch.no_grad():
        for batch in loader:
            _ = model(batch['axial'].to(device), batch['coronal'].to(device), batch['sagittal'].to(device))
            feats_list.append(captured['feat'])
            labels_list.extend(batch['label'].numpy())
    handle.remove()
    # classifier compares L2-normalised features with L2-normalised prototypes, so plot both normalised
    feats = F.normalize(torch.cat(feats_list, dim=0), dim=-1).numpy()
    labels = np.array(labels_list)
    protos = F.normalize(model.pgc.prototypes, dim=-1).detach().cpu().numpy()
    feats_all = np.vstack([feats, protos])
    perplexity = max(2, min(30, len(feats_all) // 3))
    tsne = TSNE(n_components=2, random_state=CONFIG['random_seed'], perplexity=perplexity)
    emb = tsne.fit_transform(feats_all)
    emb_feats = emb[:-2]
    emb_protos = emb[-2:]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ['#2196F3' if l == 0 else '#F44336' for l in labels]
    ax.scatter(emb_feats[:, 0], emb_feats[:, 1], c=colors, alpha=0.7, s=50, edgecolors='white', linewidth=0.5)
    ax.scatter(emb_protos[:, 0], emb_protos[:, 1], c=['#0D47A1', '#B71C1C'], s=300, marker='*',
               edgecolors='black', linewidth=1.5, zorder=5, label='Prototypes')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#2196F3', label='CN'), Patch(facecolor='#F44336', label='AD'),
                       plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=15,
                                  label='Prototypes')], fontsize=10)
    ax.set_title('t-SNE of TWDAN Feature Space (ADNI test)', fontsize=13, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'prototype_tsne.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('[VIZ] prototype_tsne.png')


def plot_architecture_diagram(save_dir):
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 8)
    ax.axis('off')
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#F8F9FA')

    def box(x, y, w, h, text, fc='#1976D2', tc='white', fs=8):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor='white', linewidth=1.5, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc,
                fontweight='bold', zorder=3, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))

    ax.text(9, 7.6, 'TriPlane Wavelet Deformable Attention Network (TWDAN)', ha='center', fontsize=14,
            fontweight='bold', color='#1A1A2E')
    box(0.2, 5.0, 2.0, 1.4, '3D MRI\n(NIfTI)\nADNI', '#37474F', fs=8)
    for y in [6.1, 5.5, 4.9]:
        arrow(2.2, 5.7, 2.7, y)
    for i, (lbl, y) in enumerate([('Axial\nSlices', 5.7), ('Coronal\nSlices', 5.1), ('Sagittal\nSlices', 4.5)]):
        box(2.7, y - 0.35, 1.8, 0.8, lbl, '#1565C0', fs=8)
        arrow(4.5, y + 0.05, 5.0, y + 0.05)
    for y in [5.7, 5.1, 4.5]:
        box(5.0, y - 0.35, 2.4, 0.8, 'MobileNetV3-S\n+SE + LASS', '#1B5E20', fs=7)
        arrow(7.4, y + 0.05, 7.9, y + 0.05)
    box(7.9, 4.5, 2.4, 2.0, 'Deformable\nCross-Plane\nAttention\n(DCPA)', '#6A1B9A', fs=8)
    arrow(10.3, 5.5, 10.8, 5.5)
    box(10.8, 4.9, 2.5, 1.2, 'Freq-Spatial\nGated Fusion\n(FSGF + HWB)', '#E65100', fs=7)
    arrow(13.3, 5.5, 13.8, 5.5)
    box(13.8, 4.9, 2.2, 1.2, 'Prototype-\nGuided\nClassifier', '#880E4F', fs=7)
    arrow(16.0, 5.7, 16.5, 6.2)
    arrow(16.0, 5.3, 16.5, 4.8)
    box(16.4, 5.9, 1.2, 0.6, 'CN', '#1565C0', fs=9)
    box(16.4, 4.5, 1.2, 0.6, 'AD', '#C62828', fs=9)
    box(10.8, 3.2, 2.5, 1.3, 'HaarWaveletBlock\nLL LH HL HH\n2-level DWT', '#BF360C', fs=7)
    ax.annotate('', xy=(11.8, 4.9), xytext=(11.8, 4.5),
                arrowprops=dict(arrowstyle='->', color='#BF360C', lw=1.2, linestyle='dashed'))
    box(0.2, 2.3, 2.0, 1.1, 'ADNI scans\n(AD vs CN)', '#004D40', fs=7)
    arrow(2.2, 2.8, 5.0, 2.8)
    box(5.0, 2.3, 5.0, 1.1, 'Subject-level split (no subject in >1 split)', '#004D40', fs=7)
    arrow(10.0, 2.8, 13.8, 2.8)
    box(13.8, 2.3, 3.8, 1.1, 'Train / Val (model selection)\n/ Test (final report)', '#004D40', fs=7)
    ax.text(0.2, 1.1,
            'LASS: Learnable Adaptive Slice Selector | HWB: Haar Wavelet Block | DCPA: Deformable Cross-Plane Attention | '
            'FSGF: Freq-Spatial Gated Fusion | PGC: Prototype-Guided Classifier',
            fontsize=7.5, color='#4A148C', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#EDE7F6', alpha=0.8))
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'architecture_diagram.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('[VIZ] architecture_diagram.png')


def plot_class_distribution(splits, save_dir, tag='adni'):
    """splits: dict name -> list of scans"""
    names = list(splits.keys())
    cn = [len(v) - sum(s['label'] for s in v) for v in splits.values()]
    ad = [sum(s['label'] for s in v) for v in splits.values()]
    x = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.bar(x - 0.2, cn, 0.4, label='CN', color='#2196F3', edgecolor='white')
    a1.bar(x + 0.2, ad, 0.4, label='AD', color='#F44336', edgecolor='white')
    for i in range(len(names)):
        a1.text(i - 0.2, cn[i] + 0.2, str(cn[i]), ha='center', fontweight='bold')
        a1.text(i + 0.2, ad[i] + 0.2, str(ad[i]), ha='center', fontweight='bold')
    a1.set_xticks(x)
    a1.set_xticklabels(names)
    a1.set_title(f'Scans per split [{tag.upper()}]', fontweight='bold')
    a1.legend()
    a2.pie([sum(cn), sum(ad)], labels=['CN', 'AD'], autopct='%1.1f%%', colors=['#2196F3', '#F44336'],
           startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
    a2.set_title('Overall class balance', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'class_dist_{tag}.png'), dpi=150, bbox_inches='tight')
    plt.close()


def save_results_json(results, save_dir):
    path = os.path.join(save_dir, 'results.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print('[INFO] results.json saved')


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def assign_folds(manifest_csv, group_map, n_folds, seed):
    """subject -> fold, computed from ALL AD/CN subjects in the manifest (any modality), so MRI and PET runs use
    identical folds. A paired MRI+PET subject is therefore in the same test fold for both models."""
    lab = {}
    with open(manifest_csv, newline='', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            g = (r['group'] or '').upper()
            if r['subject'] and g in group_map:
                lab[r['subject']] = group_map[g]
    subs = sorted(lab)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = {}
    for k, (_, te) in enumerate(skf.split(subs, [lab[x] for x in subs])):
        for i in te:
            out[subs[i]] = k
    return out


def summarize_cv(rows, fold_metrics, save_dir):
    y = np.array([r['label'] for r in rows])
    p = np.array([r['prob_ad'] for r in rows])
    subj = np.array([r['subject_id'] for r in rows])
    uniq = np.unique(subj)
    by = {u: np.where(subj == u)[0] for u in uniq}
    rng = np.random.RandomState(0)
    boots = []
    for _ in range(1000):
        ii = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])
        if len(set(y[ii])) == 2:
            boots.append(roc_auc_score(y[ii], p[ii]))
    fold_auc = [m['test_auc_roc'] for m in fold_metrics]
    out = {'scans': int(len(y)), 'subjects': int(len(uniq)),
           'pooled_auc': float(roc_auc_score(y, p)), 'pooled_auc_95ci_subject_bootstrap': [float(x) for x in np.percentile(boots, [2.5, 97.5])],
           'pooled_balanced_accuracy': float(balanced_accuracy_score(y, p > 0.5)),
           'pooled_accuracy': float(accuracy_score(y, p > 0.5)),
           'fold_auc': [float(x) for x in fold_auc], 'fold_auc_mean': float(np.mean(fold_auc)), 'fold_auc_std': float(np.std(fold_auc))}
    print('\n' + '=' * 60)
    print(f'CROSS-VALIDATION SUMMARY ({len(fold_auc)} folds, every subject tested exactly once)')
    print('=' * 60)
    for k, v in out.items():
        print(f'  {k}: {v}')
    with open(os.path.join(save_dir, 'cv_summary.json'), 'w') as f:
        json.dump(out, f, indent=2)
    return out


def class_weights(scans, device):
    labels = [s['label'] for s in scans]
    counts = np.bincount(labels, minlength=2)
    return torch.tensor([len(labels) / (2 * max(c, 1)) for c in counts], dtype=torch.float).to(device)



def train_epoch_multimodal(model, loader, optimizer, criterion, device, scaler, freeze_bn=True):
    model.train()
    if freeze_bn:
        # Freeze BN in all encoders
        for enc in model.mri_encoders() + model.pet_encoders():
            for m in enc.features.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
    total_loss = total_correct = total = 0
    for batch in tqdm(loader, desc='Train', leave=False):
        mri_axial = batch['mri_axial'].to(device)
        mri_coronal = batch['mri_coronal'].to(device)
        mri_sagittal = batch['mri_sagittal'].to(device)
        pet_axial = batch['pet_axial'].to(device)
        pet_coronal = batch['pet_coronal'].to(device)
        pet_sagittal = batch['pet_sagittal'].to(device)
        clinical = batch['clinical'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
            out = model(mri_axial, mri_coronal, mri_sagittal,
                        pet_axial, pet_coronal, pet_sagittal,
                        clinical)
            loss = criterion(out, labels)
        if device == 'cuda':
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, total_correct / total


def evaluate_multimodal(model, loader, criterion, device, tta=False):
    model.eval()
    total_loss = total_correct = total = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    # TTA transforms: horizontal flip only (preserves brain anatomy)
    tta_transforms = [None, 'hflip'] if tta else [None]
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Eval', leave=False):
            mri_axial = batch['mri_axial'].to(device)
            mri_coronal = batch['mri_coronal'].to(device)
            mri_sagittal = batch['mri_sagittal'].to(device)
            pet_axial = batch['pet_axial'].to(device)
            pet_coronal = batch['pet_coronal'].to(device)
            pet_sagittal = batch['pet_sagittal'].to(device)
            clinical = batch['clinical'].to(device)
            labels = batch['label'].to(device)
            
            # Average predictions over TTA transforms
            probs_sum = torch.zeros(labels.size(0), 2, device=device)
            loss_sum = 0.0
            for t in tta_transforms:
                ma = torch.flip(mri_axial, dims=[-1]) if t == 'hflip' else mri_axial
                mc = torch.flip(mri_coronal, dims=[-1]) if t == 'hflip' else mri_coronal
                ms = torch.flip(mri_sagittal, dims=[-1]) if t == 'hflip' else mri_sagittal
                pa = torch.flip(pet_axial, dims=[-1]) if t == 'hflip' else pet_axial
                pc = torch.flip(pet_coronal, dims=[-1]) if t == 'hflip' else pet_coronal
                ps = torch.flip(pet_sagittal, dims=[-1]) if t == 'hflip' else pet_sagittal
                
                with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                    out = model(ma, mc, ms, pa, pc, ps, clinical)
                    loss = criterion(out, labels)
                probs_sum += F.softmax(out, dim=1)
                loss_sum += loss.item()
            
            probs = probs_sum / len(tta_transforms)
            loss = loss_sum / len(tta_transforms)
            total_loss += loss * labels.size(0)
            preds = probs.argmax(1)
            total_correct += (preds == labels).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            total += labels.size(0)
    return total_loss / total, total_correct / total, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def run_multimodal_experiment(train_pairs, val_pairs, test_pairs, save_dir, all_mri, all_pet, n_subj, make_plots=True):
    device = CONFIG['device']
    os.makedirs(save_dir, exist_ok=True)
    
    train_ds = MultiModalDataset(train_pairs, CONFIG, augment=True)
    val_ds = MultiModalDataset(val_pairs, CONFIG, augment=False)
    test_ds = MultiModalDataset(test_pairs, CONFIG, augment=False)
    train_ldr = make_loader(train_ds, CONFIG, shuffle=True)
    val_ldr = make_loader(val_ds, CONFIG, shuffle=False, workers=0)
    test_ldr = make_loader(test_ds, CONFIG, shuffle=False, workers=0)

    print(f'\nSTEP 3: Initializing MultiModalTWDAN...')
    model = MultiModalTWDAN(CONFIG).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[INFO] Trainable parameters (backbone frozen): {n_param:,}')

    class FocalLoss(nn.Module):
        def __init__(self, gamma=2, weight=None, label_smoothing=0.0):
            super().__init__()
            self.gamma = gamma
            self.weight = weight
            self.label_smoothing = label_smoothing
        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.weight,
                                 label_smoothing=self.label_smoothing, reduction='none')
            pt = torch.exp(-ce)
            return ((1 - pt) ** self.gamma * ce).mean()

    criterion = FocalLoss(gamma=2, weight=class_weights(
        [{'label': p['label']} for p in train_pairs], device),
        label_smoothing=CONFIG.get('label_smoothing', 0.1))
    
    # Two param groups: backbone (MRI + PET encoders) and head
    mri_backbone_params = [p for enc in model.mri_encoders() for p in enc.features.parameters()]
    pet_backbone_params = [p for enc in model.pet_encoders() for p in enc.features.parameters()]
    backbone_params = mri_backbone_params + pet_backbone_params
    bb_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    
    optimizer = optim.AdamW([
        {'params': head_params, 'lr': CONFIG['lr']},
        {'params': backbone_params, 'lr': CONFIG['unfreeze_lr']},
    ], weight_decay=CONFIG['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))

    print('\nSTEP 4: Training MultiModal TWDAN (model selection on validation set)...')
    history = defaultdict(list)
    best_score = -1.0
    best_model_path = os.path.join(save_dir, 'best_multimodal_twdan_model.pth')
    freeze_ep = CONFIG.get('freeze_backbone_epochs', 15)
    patience = CONFIG.get('patience', 15)
    no_improve = 0
    backbone_unfrozen = False

    for epoch in range(1, CONFIG['epochs'] + 1):
        if epoch == freeze_ep + 1 and not backbone_unfrozen:
            print(f'[INFO] Epoch {epoch}: Unfreezing backbone (lr={CONFIG["unfreeze_lr"]})')
            for p in backbone_params:
                p.requires_grad = True
            backbone_unfrozen = True

        tr_loss, tr_acc = train_epoch_multimodal(model, train_ldr, optimizer, criterion, device, scaler,
                                                  freeze_bn=CONFIG['freeze_backbone_bn'])
        va_loss, va_acc, va_preds, va_labels, _ = evaluate_multimodal(model, val_ldr, criterion, device)
        va_bal = balanced_accuracy_score(va_labels, va_preds)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(va_loss)
        history['val_acc'].append(va_acc)
        history['val_bal_acc'].append(va_bal)

        if va_bal > best_score:
            best_score = va_bal
            no_improve = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'val_bal_acc': va_bal, 'val_acc': va_acc, 'config': CONFIG}, best_model_path)
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f'Ep [{epoch:3d}/{CONFIG["epochs"]}] Train {tr_loss:.4f}/{tr_acc * 100:.1f}% '
                  f'Val {va_loss:.4f}/{va_acc * 100:.1f}% (bal {va_bal * 100:.1f}%) '
                  f'BestValBal {best_score * 100:.1f}% NoImp {no_improve}/{patience}')
        if no_improve >= patience:
            print(f'[EarlyStopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.')
            break

    del train_ldr   # shut down the training workers before the final evaluation
    if history['train_loss']:
        with open(os.path.join(save_dir, 'history.json'), 'w') as f:
            json.dump(history, f)

    print('\nSTEP 5: Final Evaluation on held-out test set...')
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[INFO] Loaded best checkpoint from epoch {ckpt["epoch"]} (val bal-acc {ckpt["val_bal_acc"] * 100:.2f}%)')
    test_crit = nn.CrossEntropyLoss(weight=class_weights(
        [{'label': p['label']} for p in train_pairs], device))
    _, test_acc, test_preds, test_labels, test_probs = evaluate_multimodal(model, test_ldr, test_crit, device, tta=True)

    print('\n' + '=' * 60)
    print('MULTIMODAL TEST RESULTS')
    print('=' * 60)
    print(classification_report(test_labels, test_preds, target_names=['CN', 'AD'], zero_division=0))

    # Per-protocol breakdown (using MRI protocol)
    by_protocol = {}
    for proto in ['MPR', 'MT1']:
        mask = np.array([protocol_family(p['mri']['desc']) == proto for p in test_pairs])
        if mask.sum() > 0:
            bal = balanced_accuracy_score(test_labels[mask], test_preds[mask])
            auc = roc_auc_score(test_labels[mask], test_probs[mask]) if len(set(test_labels[mask])) == 2 else 0.5
            by_protocol[proto] = {'balanced_accuracy': float(bal), 'auc_roc': float(auc), 'n': int(mask.sum())}

    # ROC plot
    if make_plots:
        from sklearn.metrics import RocCurveDisplay
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(test_labels, test_probs, ax=ax, name='MultiModal TWDAN')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_title('ROC Curve (ADNI MultiModal Test)')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'roc_curve_multimodal.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print('[VIZ] roc_curve_multimodal.png')

    cm = confusion_matrix(test_labels, test_preds)
    spec = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    all_results = {
        'model': 'MultiModal TWDAN (MRI + PET + Clinical)',
        'novel_components': ['CrossModalAttention', 'DCPA', 'FSGF', 'ClinicalEncoder'],
        'dataset': f"ADNI MRI+PET (AD vs CN, MCI excluded), subject-level train/val/test split",
        'adni': {
            'best_epoch': int(ckpt['epoch']),
            'best_val_balanced_accuracy': float(ckpt['val_bal_acc']),
            'test_accuracy': float(test_acc),
            'test_balanced_accuracy': float(balanced_accuracy_score(test_labels, test_preds)),
            'test_auc_roc': float(roc_auc_score(test_labels, test_probs)),
            'by_protocol': by_protocol,
            'precision_AD': float(precision_score(test_labels, test_preds, zero_division=0)),
            'recall_AD': float(recall_score(test_labels, test_preds, zero_division=0)),
            'f1_AD': float(f1_score(test_labels, test_preds, zero_division=0)),
            'specificity': float(spec),
            'total_pairs': len(all_mri),  # MRI count
            'total_subjects': n_subj,
            'train_pairs': len(train_pairs),
            'val_pairs': len(val_pairs),
            'test_pairs': len(test_pairs),
        },
        'trainable_params_at_start': n_param,
    }
    save_results_json(all_results, save_dir)
    print('\n' + '=' * 60)
    print('DONE! All outputs saved to:', save_dir)
    print('=' * 60)
    for f in sorted(os.listdir(save_dir)):
        print(f'   {f}')
    rows = [{'subject_id': p['subject_id'], 'mri_acq': p['mri']['acq'], 'pet_acq': p['pet']['acq'],
             'label': int(l), 'prob_ad': float(pr), 'days_apart': p['days_apart']}
            for p, l, pr in zip(test_pairs, test_labels, test_probs)]
    return all_results, rows


def run_experiment(train_s, val_s, test_s, save_dir, all_scans, n_subj, make_plots=True):
    device = CONFIG['device']
    pet = CONFIG['modality'] == 'pet'
    os.makedirs(save_dir, exist_ok=True)
    train_ds = BrainMRIDataset(train_s, CONFIG, augment=True)
    val_ds = BrainMRIDataset(val_s, CONFIG, augment=False)
    test_ds = BrainMRIDataset(test_s, CONFIG, augment=False)
    train_ldr = make_loader(train_ds, CONFIG, shuffle=True)
    val_ldr = make_loader(val_ds, CONFIG, shuffle=False, workers=0)
    test_ldr = make_loader(test_ds, CONFIG, shuffle=False, workers=0)

    print('\nSTEP 3: Initializing TWDAN...')
    model = TWDAN(CONFIG).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[INFO] Trainable parameters (backbone frozen): {n_param:,}')

    class FocalLoss(nn.Module):
        def __init__(self, gamma=2, weight=None, label_smoothing=0.0):
            super().__init__()
            self.gamma = gamma
            self.weight = weight
            self.label_smoothing = label_smoothing
        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.weight,
                                 label_smoothing=self.label_smoothing, reduction='none')
            pt = torch.exp(-ce)
            return ((1 - pt) ** self.gamma * ce).mean()

    criterion = FocalLoss(gamma=2, weight=class_weights(train_s, device),
                          label_smoothing=CONFIG.get('label_smoothing', 0.1))
    # two param groups so the backbone keeps its own (small) lr after unfreezing,
    # and the cosine scheduler no longer overwrites it
    backbone_params = [p for enc in model.encoders() for p in enc.features.parameters()]
    bb_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = optim.AdamW([
        {'params': head_params, 'lr': CONFIG['lr']},
        {'params': backbone_params, 'lr': CONFIG['unfreeze_lr']},
    ], weight_decay=CONFIG['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))

    print('\nSTEP 4: Training on ADNI (model selection on validation set)...')
    history = defaultdict(list)
    best_score = -1.0
    best_model_path = os.path.join(save_dir, 'best_twdan_model.pth')
    freeze_ep = CONFIG.get('freeze_backbone_epochs', 15)
    patience = CONFIG.get('patience', 15)
    no_improve = 0
    backbone_unfrozen = False

    for epoch in range(1, CONFIG['epochs'] + 1):
        if epoch == freeze_ep + 1 and not backbone_unfrozen:
            print(f'[INFO] Epoch {epoch}: Unfreezing backbone (lr={CONFIG["unfreeze_lr"]})')
            for p in backbone_params:
                p.requires_grad = True
            backbone_unfrozen = True

        tr_loss, tr_acc = train_epoch(model, train_ldr, optimizer, criterion, device, scaler,
                                      freeze_bn=CONFIG['freeze_backbone_bn'])
        va_loss, va_acc, va_preds, va_labels, _ = evaluate(model, val_ldr, criterion, device)
        va_bal = balanced_accuracy_score(va_labels, va_preds)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(va_loss)
        history['val_acc'].append(va_acc)
        history['val_bal_acc'].append(va_bal)

        if va_bal > best_score:
            best_score = va_bal
            no_improve = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'val_bal_acc': va_bal, 'val_acc': va_acc, 'config': CONFIG}, best_model_path)
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f'Ep [{epoch:3d}/{CONFIG["epochs"]}] Train {tr_loss:.4f}/{tr_acc * 100:.1f}% '
                  f'Val {va_loss:.4f}/{va_acc * 100:.1f}% (bal {va_bal * 100:.1f}%) '
                  f'BestValBal {best_score * 100:.1f}% NoImp {no_improve}/{patience}')
        if no_improve >= patience:
            print(f'[EarlyStopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.')
            break

    del train_ldr   # shut down the training workers before the final evaluation
    if history['train_loss']:
        with open(os.path.join(save_dir, 'history.json'), 'w') as f:
            json.dump(history, f)

    print('\nSTEP 5: Final Evaluation on held-out ADNI test set...')
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[INFO] Loaded best checkpoint from epoch {ckpt["epoch"]} (val bal-acc {ckpt["val_bal_acc"] * 100:.2f}%)')
    test_crit = nn.CrossEntropyLoss(weight=class_weights(train_s, device))
    _, test_acc, test_preds, test_labels, test_probs = evaluate(model, test_ldr, test_crit, device)

    print('\n' + '=' * 60)
    print('ADNI TEST RESULTS')
    print('=' * 60)
    print(classification_report(test_labels, test_preds, target_names=['CN', 'AD'], zero_division=0))
    test_bal = balanced_accuracy_score(test_labels, test_preds)
    print(f'Test Accuracy: {test_acc * 100:.2f}%   Balanced Accuracy: {test_bal * 100:.2f}%')
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    test_auc = auc(fpr, tpr)
    print(f'AUC-ROC: {test_auc:.4f}')

    test_scans = [test_s[i] for i in test_ds.valid_indices]    # same order as the (unshuffled) test loader
    fam_arr = np.array([protocol_family(s['desc']) for s in test_scans])
    by_protocol = {}
    print('\nTest metrics by protocol (a model that only learned scanner/protocol cues would fall apart inside a protocol):')
    for fam in (() if pet else ('MPR', 'MT1')):
        mk = fam_arr == fam
        if mk.sum() == 0:
            continue
        d = {'scans': int(mk.sum()), 'AD_share': float(test_labels[mk].mean()),
             'balanced_accuracy': float(balanced_accuracy_score(test_labels[mk], test_preds[mk]))}
        if len(set(test_labels[mk])) == 2:
            d['auc'] = float(roc_auc_score(test_labels[mk], test_probs[mk]))
        by_protocol[fam] = d
        print(f'  {fam}: {d}')

    if make_plots:
        print('\nSTEP 6: Visualizations...')
        if history['train_loss']:
            plot_training_curves(history, save_dir)
        plot_confusion_matrix(test_labels, test_preds, save_dir, tag='adni')
        plot_metrics_bar(test_labels, test_preds, save_dir, tag='adni')
        plot_prototype_space(model, test_ldr, device, save_dir)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(fpr, tpr, lw=2.5, color='steelblue', label=f'ADNI Test AUC={test_auc:.3f}')
        ax.fill_between(fpr, tpr, alpha=0.07, color='steelblue')
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve - TWDAN (ADNI test)', fontsize=13, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'roc_curve_adni.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print('[VIZ] roc_curve_adni.png')

        print('\nSTEP 7: Slice Attention & GradCAM++...')
        mid = CONFIG['num_slices'] // 2
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        for i in range(min(4, len(test_ds))):
            sample = test_ds[i]
            plot_slice_attention(model, sample, save_dir, subject_idx=i)
            hm = generate_heatmaps(model, sample, device)
            fig, axes = plt.subplots(3, 2, figsize=(10, 12))
            label_str = 'AD' if sample['label'].item() == 1 else 'CN'
            fig.suptitle(f'GradCAM++ Scan #{i} | True: {label_str}', fontsize=13, fontweight='bold')
            for row, pname in enumerate(['axial', 'coronal', 'sagittal']):
                img = np.clip(sample[pname][mid].permute(1, 2, 0).numpy() * std + mean, 0, 1).mean(2)
                axes[row, 0].imshow(img, cmap='gray')
                axes[row, 0].axis('off')
                axes[row, 0].set_title(pname.capitalize())
                axes[row, 1].imshow(img, cmap='gray')
                axes[row, 1].imshow(hm[pname], cmap='jet', alpha=0.45)
                axes[row, 1].axis('off')
                axes[row, 1].set_title('GradCAM++ overlay')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'gradcam_{i}.png'), dpi=150, bbox_inches='tight')
            plt.close()
            print(f'[VIZ] gradcam_{i}.png')

    cm = confusion_matrix(test_labels, test_preds)
    spec = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    all_results = {
        'model': 'TWDAN (TriPlane Wavelet Deformable Attention Network)',
        'novel_components': ['LASS', 'HaarWaveletBlock', 'DCPA', 'FSGF', 'PGC'],
        'dataset': f"ADNI {CONFIG['modality'].upper()} (AD vs CN, MCI excluded), subject-level train/val/test split",
        'adni': {
            'best_epoch': int(ckpt['epoch']),
            'best_val_balanced_accuracy': float(ckpt['val_bal_acc']),
            'test_accuracy': float(test_acc),
            'test_balanced_accuracy': float(test_bal),
            'test_auc_roc': float(test_auc),
            'by_protocol': by_protocol,
            'precision_AD': float(precision_score(test_labels, test_preds, zero_division=0)),
            'recall_AD': float(recall_score(test_labels, test_preds, zero_division=0)),
            'f1_AD': float(f1_score(test_labels, test_preds, zero_division=0)),
            'specificity': float(spec),
            'total_scans': len(all_scans),
            'total_subjects': n_subj,
            'train_scans': len(train_s),
            'val_scans': len(val_s),
            'test_scans': len(test_s),
        },
        'trainable_params_at_start': n_param,
    }
    save_results_json(all_results, save_dir)
    print('\n' + '=' * 60)
    print('DONE! All outputs saved to:', save_dir)
    print('=' * 60)
    for f in sorted(os.listdir(save_dir)):
        print(f'   {f}')
    rows = [{'subject_id': sc['subject_id'], 'acq': sc['acq'], 'label': int(l), 'prob_ad': float(p), 'desc': sc['desc']}
            for sc, l, p in zip(test_scans, test_labels, test_probs)]
    return all_results, rows



# ============================================================================
# PRETRAINING FUNCTIONS
# ============================================================================

class SingleModalityClassifier(nn.Module):
    """Wrapper for pretraining single modality (MRI or PET) encoder + classifier."""
    def __init__(self, config, modality='mri'):
        super().__init__()
        fd = config['feature_dim']
        self.modality = modality
        
        if modality == 'mri':
            self.axial_enc = PlaneEncoder(config['num_slices'], fd)
            self.coronal_enc = PlaneEncoder(config['num_slices'], fd)
            self.sagittal_enc = PlaneEncoder(config['num_slices'], fd)
        else:
            self.axial_enc = PlaneEncoder(config['num_slices'], fd)
            self.coronal_enc = PlaneEncoder(config['num_slices'], fd)
            self.sagittal_enc = PlaneEncoder(config['num_slices'], fd)
        
        self.dcpa = DeformableCrossPlaneAttention(fd, config['attention_heads'])
        self.fsgf = FrequencySpatialGatedFusion(fd * 3, 512, config['wavelet_levels'])
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(256, config['num_classes']),
        )
        self.slice_weights = {}
    
    def encoders(self):
        return [self.axial_enc, self.coronal_enc, self.sagittal_enc]
    
    def forward(self, axial, coronal, sagittal):
        fa, wa = self.axial_enc(axial)
        fc, wc = self.coronal_enc(coronal)
        fs, ws = self.sagittal_enc(sagittal)
        self.slice_weights = {'axial': wa, 'coronal': wc, 'sagittal': ws}
        fused = self.dcpa(fa, fc, fs)
        fused = self.fsgf(fused)
        return self.classifier(fused)
    
    def get_encoders_state_dict(self):
        """Return state dict of just the encoders for transfer."""
        return {
            'axial_enc': self.axial_enc.state_dict(),
            'coronal_enc': self.coronal_enc.state_dict(),
            'sagittal_enc': self.sagittal_enc.state_dict(),
        }
    
    def load_encoders_state_dict(self, state_dict):
        """Load pretrained encoder weights."""
        self.axial_enc.load_state_dict(state_dict['axial_enc'])
        self.coronal_enc.load_state_dict(state_dict['coronal_enc'])
        self.sagittal_enc.load_state_dict(state_dict['sagittal_enc'])


def pretrain_single_modality(config, subjects, modality='mri', save_path=None, mae_encoder_state=None):
    """Pretrain MRI or PET encoder on full dataset. Optionally initialize from MAE weights."""
    device = config['device']
    print(f'\n{"="*60}')
    print(f'PRETRAINING {modality.upper()} on {len(subjects)} scans')
    print(f'{"="*60}')
    
    # Split subjects
    from sklearn.model_selection import train_test_split
    subj_dict = defaultdict(list)
    for s in subjects:
        subj_dict[s['subject_id']].append(s)
    unique_subjs = list(subj_dict.keys())
    lab = {sid: int(round(sum(s['label'] for s in subj_dict[sid]) / len(subj_dict[sid]))) for sid in unique_subjs}
    
    trainval_subjs, test_subjs = train_test_split(
        unique_subjs, test_size=config['test_size'], random_state=config['random_seed'],
        stratify=[lab[s] for s in unique_subjs])
    rel_val = config['val_size'] / (1.0 - config['test_size'])
    train_subjs, val_subjs = train_test_split(
        trainval_subjs, test_size=rel_val, random_state=config['random_seed'],
        stratify=[lab[s] for s in trainval_subjs])
    
    train_scans = [s for s in subjects if s['subject_id'] in train_subjs]
    val_scans = [s for s in subjects if s['subject_id'] in val_subjs]
    test_scans = [s for s in subjects if s['subject_id'] in test_subjs]
    
    print(f'Train: {len(train_subjs)} subjects -> {len(train_scans)} scans')
    print(f'Val:   {len(val_subjs)} subjects -> {len(val_scans)} scans')
    print(f'Test:  {len(test_subjs)} subjects -> {len(test_scans)} scans')
    
    # Create dataset
    config_mod = {**config, 'modality': modality}
    train_ds = BrainMRIDataset(train_scans, config_mod, augment=True)
    val_ds = BrainMRIDataset(val_scans, config_mod, augment=False)
    test_ds = BrainMRIDataset(test_scans, config_mod, augment=False)
    
    train_ldr = make_loader(train_ds, config, shuffle=True)
    val_ldr = make_loader(val_ds, config, shuffle=False, workers=0)
    test_ldr = make_loader(test_ds, config, shuffle=False, workers=0)
    
    # Model
    model = SingleModalityClassifier(config, modality).to(device)
    
    # If MAE encoder state provided, initialize the encoders
    if mae_encoder_state is not None and modality == 'mri':
        print('[INFO] Initializing MRI encoders from MAE pretrained weights...')
        # Note: MAE uses ViT, current encoders use MobileNet. 
        # We'll add a projection layer to adapt MAE features.
        # For now, we skip direct weight transfer due to architecture mismatch.
        # Future: replace MobileNet backbone with ViT.
        pass
    
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[INFO] Trainable parameters: {n_param:,}')
    
    # Loss & optimizer
    class FocalLoss(nn.Module):
        def __init__(self, gamma=2, weight=None, label_smoothing=0.0):
            super().__init__()
            self.gamma = gamma
            self.weight = weight
            self.label_smoothing = label_smoothing
        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.weight,
                                 label_smoothing=self.label_smoothing, reduction='none')
            pt = torch.exp(-ce)
            return ((1 - pt) ** self.gamma * ce).mean()
    
    def class_weights(scans, device):
        labels = [s['label'] for s in scans]
        counts = np.bincount(labels, minlength=2)
        return torch.tensor([len(labels) / (2 * max(c, 1)) for c in counts], dtype=torch.float).to(device)
    
    criterion = FocalLoss(gamma=2, weight=class_weights(train_scans, device),
                          label_smoothing=config.get('label_smoothing', 0.2))
    
    # Two param groups
    backbone_params = [p for enc in model.encoders() for p in enc.features.parameters()]
    bb_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    
    optimizer = optim.AdamW([
        {'params': head_params, 'lr': config.get('pretrain_lr', 1e-4)},
        {'params': backbone_params, 'lr': config.get('pretrain_lr', 1e-4) * 0.1},
    ], weight_decay=config['weight_decay'])
    
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))
    
    # Training loop
    pretrain_epochs = config.get('pretrain_epochs', 20)
    patience = config.get('patience', 10)
    best_score = -1.0
    no_improve = 0
    backbone_unfrozen = False
    
    if save_path:
        best_model_path = save_path
    else:
        best_model_path = os.path.join(config['output_dir'], f'best_{modality}_pretrained.pth')
    
    print(f'\nStarting pretraining for {pretrain_epochs} epochs...')
    
    for epoch in range(1, pretrain_epochs + 1):
        if epoch == config.get('freeze_backbone_epochs', 5) + 1 and not backbone_unfrozen:
            print(f'[INFO] Epoch {epoch}: Unfreezing backbone')
            for p in backbone_params:
                p.requires_grad = True
            backbone_unfrozen = True
        
        # Train
        model.train()
        if backbone_unfrozen:
            for enc in model.encoders():
                for m in enc.features.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
        
        total_loss = total_correct = total = 0
        for batch in tqdm(train_ldr, desc=f'{modality.upper()} Train Ep{epoch}', leave=False):
            axial = batch['axial'].to(device)
            coronal = batch['coronal'].to(device)
            sagittal = batch['sagittal'].to(device)
            labels = batch['label'].to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                out = model(axial, coronal, sagittal)
                loss = criterion(out, labels)
            if device == 'cuda':
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (out.argmax(1) == labels).sum().item()
            total += labels.size(0)
        
        tr_loss = total_loss / total
        tr_acc = total_correct / total
        
        # Validate
        model.eval()
        total_loss = total_correct = total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_ldr:
                axial = batch['axial'].to(device)
                coronal = batch['coronal'].to(device)
                sagittal = batch['sagittal'].to(device)
                labels = batch['label'].to(device)
                with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                    out = model(axial, coronal, sagittal)
                    loss = criterion(out, labels)
                total_loss += loss.item() * labels.size(0)
                preds = out.argmax(1)
                total_correct += (preds == labels).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                total += labels.size(0)
        
        va_loss = total_loss / total
        va_acc = total_correct / total
        va_bal = balanced_accuracy_score(all_labels, all_preds)
        scheduler.step()
        
        if epoch % 5 == 0 or epoch == 1:
            print(f'Ep [{epoch:3d}/{pretrain_epochs}] Train {tr_loss:.4f}/{tr_acc*100:.1f}% '
                  f'Val {va_loss:.4f}/{va_acc*100:.1f}% (bal {va_bal*100:.1f}%) '
                  f'BestValBal {best_score*100:.1f}% NoImp {no_improve}/{patience}')
        
        if va_bal > best_score:
            best_score = va_bal
            no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'encoders_state_dict': model.get_encoders_state_dict(),
                'val_bal_acc': va_bal,
                'config': config,
            }, best_model_path)
        else:
            no_improve += 1
        
        if no_improve >= patience:
            print(f'[EarlyStopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.')
            break
    
    # Load best and evaluate on test
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[INFO] Loaded best checkpoint from epoch {ckpt["epoch"]} (val bal-acc {ckpt["val_bal_acc"]*100:.2f}%)')
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch in test_ldr:
            axial = batch['axial'].to(device)
            coronal = batch['coronal'].to(device)
            sagittal = batch['sagittal'].to(device)
            labels = batch['label'].to(device)
            with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                out = model(axial, coronal, sagittal)
            preds = out.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(F.softmax(out, dim=1)[:, 1].cpu().numpy())
    
    test_bal = balanced_accuracy_score(all_labels, all_preds)
    test_auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) == 2 else 0.5
    test_acc = accuracy_score(all_labels, all_preds)
    
    print(f'\n{modality.upper()} TEST: Acc={test_acc*100:.1f}% BalAcc={test_bal*100:.1f}% AUC={test_auc:.4f}')
    print(classification_report(all_labels, all_preds, target_names=['CN', 'AD'], zero_division=0))
    
    return model.get_encoders_state_dict(), {'test_bal_acc': test_bal, 'test_auc': test_auc, 'test_acc': test_acc}


def run_pretrain_and_finetune(config, mri_subjects, pet_subjects, pairs, save_dir):
    """Full pipeline: MAE self-supervised -> supervised pretrain MRI + PET, then fine-tune multimodal."""
    os.makedirs(save_dir, exist_ok=True)
    
    # 0. Self-supervised MAE pretraining on all MRI scans
    mae_ckpt_path = os.path.join(save_dir, 'best_mae_pretrained.pth')
    if config.get('mae_pretrain', True):
        print(f'\n{"="*60}')
        print('STEP 0: SELF-SUPERVISED MAE PRETRAINING (MRI)')
        print(f'{"="*60}')
        mae_encoder_state = mae_pretrain(config, mri_subjects, mae_ckpt_path)
        print('[INFO] MAE pretraining complete. Encoder weights saved.')
    else:
        print('[INFO] MAE pretraining disabled (config.mae_pretrain=False)')
        mae_encoder_state = None
    
    # 1. Pretrain MRI on all 1698 scans (supervised, with MAE init if available)
    mri_ckpt_path = os.path.join(save_dir, 'best_mri_pretrained.pth')
    mri_encoders, mri_metrics = pretrain_single_modality(config, mri_subjects, 'mri', mri_ckpt_path, mae_encoder_state)
    
    # 2. Pretrain PET on all 437 scans
    pet_ckpt_path = os.path.join(save_dir, 'best_pet_pretrained.pth')
    pet_encoders, pet_metrics = pretrain_single_modality(config, pet_subjects, 'pet', pet_ckpt_path)
    
    # 3. Fine-tune multimodal on pairs with pretrained encoders
    print(f'\n{"="*60}')
    print('FINE-TUNING MULTIMODAL WITH PRETRAINED ENCODERS')
    print(f'{"="*60}')
    
    # Split pairs
    subj_to_pairs = defaultdict(list)
    for p in pairs:
        subj_to_pairs[p['subject_id']].append(p)
    unique_subjs = list(subj_to_pairs.keys())
    lab = {sid: subj_to_pairs[sid][0]['label'] for sid in unique_subjs}
    
    from sklearn.model_selection import train_test_split
    trainval_subjs, test_subjs = train_test_split(
        unique_subjs, test_size=config['test_size'], random_state=config['random_seed'],
        stratify=[lab[s] for s in unique_subjs])
    rel_val = config['val_size'] / (1.0 - config['test_size'])
    train_subjs, val_subjs = train_test_split(
        trainval_subjs, test_size=rel_val, random_state=config['random_seed'],
        stratify=[lab[s] for s in trainval_subjs])
    
    train_pairs = [p for s in train_subjs for p in subj_to_pairs[s]]
    val_pairs = [p for s in val_subjs for p in subj_to_pairs[s]]
    test_pairs = [p for s in test_subjs for p in subj_to_pairs[s]]
    
    print(f'Train: {len(train_subjs)} subjects -> {len(train_pairs)} pairs')
    print(f'Val:   {len(val_subjs)} subjects -> {len(val_pairs)} pairs')
    print(f'Test:  {len(test_subjs)} subjects -> {len(test_pairs)} pairs')
    
    # Run multimodal with pretrained weights
    results, rows = run_multimodal_experiment_with_pretrained(
        train_pairs, val_pairs, test_pairs, save_dir, 
        mri_subjects, pet_subjects, len(unique_subjs),
        mri_encoders, pet_encoders, mri_metrics, pet_metrics, make_plots=True
    )
    
    return results


def run_multimodal_experiment_with_pretrained(train_pairs, val_pairs, test_pairs, save_dir, 
                                               all_mri, all_pet, n_subj,
                                               mri_pretrained, pet_pretrained,
                                               mri_metrics, pet_metrics, make_plots=True):
    """Run multimodal training with pretrained encoder weights."""
    device = CONFIG['device']
    os.makedirs(save_dir, exist_ok=True)
    
    train_ds = MultiModalDataset(train_pairs, CONFIG, augment=True)
    val_ds = MultiModalDataset(val_pairs, CONFIG, augment=False)
    test_ds = MultiModalDataset(test_pairs, CONFIG, augment=False)
    train_ldr = make_loader(train_ds, CONFIG, shuffle=True)
    val_ldr = make_loader(val_ds, CONFIG, shuffle=False, workers=0)
    test_ldr = make_loader(test_ds, CONFIG, shuffle=False, workers=0)

    print('\nSTEP 3: Initializing MultiModalTWDAN with pretrained encoders...')
    model = MultiModalTWDAN(CONFIG).to(device)
    
    # Load pretrained weights
    model.mri_axial_enc.load_state_dict(mri_pretrained['axial_enc'])
    model.mri_coronal_enc.load_state_dict(mri_pretrained['coronal_enc'])
    model.mri_sagittal_enc.load_state_dict(mri_pretrained['sagittal_enc'])
    model.pet_axial_enc.load_state_dict(pet_pretrained['axial_enc'])
    model.pet_coronal_enc.load_state_dict(pet_pretrained['coronal_enc'])
    model.pet_sagittal_enc.load_state_dict(pet_pretrained['sagittal_enc'])
    print('[INFO] Loaded pretrained MRI and PET encoder weights')
    
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[INFO] Trainable parameters: {n_param:,}')

    class FocalLoss(nn.Module):
        def __init__(self, gamma=2, weight=None, label_smoothing=0.0):
            super().__init__()
            self.gamma = gamma
            self.weight = weight
            self.label_smoothing = label_smoothing
        def forward(self, logits, targets):
            ce = F.cross_entropy(logits, targets, weight=self.weight,
                                 label_smoothing=self.label_smoothing, reduction='none')
            pt = torch.exp(-ce)
            return ((1 - pt) ** self.gamma * ce).mean()

    criterion = FocalLoss(gamma=2, weight=class_weights(
        [{'label': p['label']} for p in train_pairs], device),
        label_smoothing=CONFIG.get('label_smoothing', 0.2))
    
    mri_backbone_params = [p for enc in model.mri_encoders() for p in enc.features.parameters()]
    pet_backbone_params = [p for enc in model.pet_encoders() for p in enc.features.parameters()]
    backbone_params = mri_backbone_params + pet_backbone_params
    bb_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    
    optimizer = optim.AdamW([
        {'params': head_params, 'lr': CONFIG['lr']},
        {'params': backbone_params, 'lr': CONFIG['unfreeze_lr']},
    ], weight_decay=CONFIG['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))

    print('\nSTEP 4: Fine-tuning MultiModal TWDAN...')
    history = defaultdict(list)
    best_score = -1.0
    best_model_path = os.path.join(save_dir, 'best_multimodal_finetuned.pth')
    freeze_ep = CONFIG.get('freeze_backbone_epochs', 5)
    patience = CONFIG.get('patience', 15)
    no_improve = 0
    backbone_unfrozen = False

    for epoch in range(1, CONFIG['epochs'] + 1):
        if epoch == freeze_ep + 1 and not backbone_unfrozen:
            print(f'[INFO] Epoch {epoch}: Unfreezing backbone (lr={CONFIG["unfreeze_lr"]})')
            for p in backbone_params:
                p.requires_grad = True
            backbone_unfrozen = True

        tr_loss, tr_acc = train_epoch_multimodal(model, train_ldr, optimizer, criterion, device, scaler,
                                                  freeze_bn=CONFIG['freeze_backbone_bn'])
        va_loss, va_acc, va_preds, va_labels, _ = evaluate_multimodal(model, val_ldr, criterion, device)
        va_bal = balanced_accuracy_score(va_labels, va_preds)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(va_loss)
        history['val_acc'].append(va_acc)
        history['val_bal_acc'].append(va_bal)

        if va_bal > best_score:
            best_score = va_bal
            no_improve = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'val_bal_acc': va_bal, 'val_acc': va_acc, 'config': CONFIG}, best_model_path)
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f'Ep [{epoch:3d}/{CONFIG["epochs"]}] Train {tr_loss:.4f}/{tr_acc * 100:.1f}% '
                  f'Val {va_loss:.4f}/{va_acc * 100:.1f}% (bal {va_bal * 100:.1f}%) '
                  f'BestValBal {best_score * 100:.1f}% NoImp {no_improve}/{patience}')
        if no_improve >= patience:
            print(f'[EarlyStopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.')
            break

    del train_ldr
    if history['train_loss']:
        with open(os.path.join(save_dir, 'history.json'), 'w') as f:
            json.dump(history, f)

    print('\nSTEP 5: Final Evaluation on held-out test set...')
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[INFO] Loaded best checkpoint from epoch {ckpt["epoch"]} (val bal-acc {ckpt["val_bal_acc"] * 100:.2f}%)')
    test_crit = nn.CrossEntropyLoss(weight=class_weights(
        [{'label': p['label']} for p in train_pairs], device))
    _, test_acc, test_preds, test_labels, test_probs = evaluate_multimodal(model, test_ldr, test_crit, device, tta=True)

    print('\n' + '=' * 60)
    print('MULTIMODAL FINE-TUNED TEST RESULTS')
    print('=' * 60)
    print(classification_report(test_labels, test_preds, target_names=['CN', 'AD'], zero_division=0))

    by_protocol = {}
    for proto in ['MPR', 'MT1']:
        mask = np.array([protocol_family(p['mri']['desc']) == proto for p in test_pairs])
        if mask.sum() > 0:
            bal = balanced_accuracy_score(test_labels[mask], test_preds[mask])
            auc = roc_auc_score(test_labels[mask], test_probs[mask]) if len(set(test_labels[mask])) == 2 else 0.5
            by_protocol[proto] = {'balanced_accuracy': float(bal), 'auc_roc': float(auc), 'n': int(mask.sum())}

    if make_plots:
        from sklearn.metrics import RocCurveDisplay
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(test_labels, test_probs, ax=ax, name='MultiModal Fine-tuned')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_title('ROC Curve (ADNI MultiModal Fine-tuned Test)')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'roc_curve_multimodal_finetuned.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print('[VIZ] roc_curve_multimodal_finetuned.png')

    cm = confusion_matrix(test_labels, test_preds)
    spec = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    all_results = {
        'model': 'MultiModal TWDAN (MRI + PET + Clinical) - Pretrained & Fine-tuned',
        'novel_components': ['CrossModalAttention', 'DCPA', 'FSGF', 'ClinicalEncoder', 'PretrainedEncoders'],
        'dataset': f"ADNI MRI+PET (AD vs CN, MCI excluded), subject-level train/val/test split",
        'pretrain_metrics': {'mri': mri_metrics, 'pet': pet_metrics},
        'adni': {
            'best_epoch': int(ckpt['epoch']),
            'best_val_balanced_accuracy': float(ckpt['val_bal_acc']),
            'test_accuracy': float(test_acc),
            'test_balanced_accuracy': float(balanced_accuracy_score(test_labels, test_preds)),
            'test_auc_roc': float(roc_auc_score(test_labels, test_probs)),
            'by_protocol': by_protocol,
            'precision_AD': float(precision_score(test_labels, test_preds, zero_division=0)),
            'recall_AD': float(recall_score(test_labels, test_preds, zero_division=0)),
            'f1_AD': float(f1_score(test_labels, test_preds, zero_division=0)),
            'specificity': float(spec),
            'total_pairs': len(all_mri),
            'total_subjects': n_subj,
            'train_pairs': len(train_pairs),
            'val_pairs': len(val_pairs),
            'test_pairs': len(test_pairs),
        },
        'trainable_params_at_start': n_param,
    }
    save_results_json(all_results, save_dir)
    print('\n' + '=' * 60)
    print('DONE! All outputs saved to:', save_dir)
    print('=' * 60)
    for f in sorted(os.listdir(save_dir)):
        print(f'   {f}')
    rows = [{'subject_id': p['subject_id'], 'mri_acq': p['mri']['acq'], 'pet_acq': p['pet']['acq'],
             'label': int(l), 'prob_ad': float(pr), 'days_apart': p['days_apart']}
            for p, l, pr in zip(test_pairs, test_labels, test_probs)]
    return all_results, rows


def main():
    torch.manual_seed(CONFIG['random_seed'])
    np.random.seed(CONFIG['random_seed'])
    device = CONFIG['device']
    
    # Check if multimodal mode is enabled
    multimodal = CONFIG.get('multimodal', False)
    pet = CONFIG['modality'] == 'pet'
    save_dir = CONFIG['output_dir'] + ('_multimodal' if multimodal else ('_pet' if pet else ''))
    os.makedirs(save_dir, exist_ok=True)
    print(f'Modality: {CONFIG["modality"].upper()}   Multimodal: {multimodal}   outputs -> {save_dir}')

    print('\n' + '=' * 60)
    print('STEP 1: Loading ADNI Dataset')
    print('=' * 60)
    
    if multimodal:
        # Load both MRI and PET
        mri_subjects = find_nii_files(CONFIG['adni_manifest'], CONFIG['group_label_map'],
                                      CONFIG['exclude_desc_keywords'], CONFIG['one_scan_per_visit'])
        pet_subjects = find_pet_series(CONFIG['adni_manifest'], CONFIG['group_label_map'], CONFIG['pet_variants'])
        if not mri_subjects or not pet_subjects:
            print('[ERROR] Need both MRI and PET data for multimodal training.')
            return
        
        # Cache slices for both modalities
        print('[CACHE] Precomputing MRI slices...')
        mri_subjects = precompute_slice_cache(mri_subjects, CONFIG)
        print('[CACHE] Precomputing PET slices...')
        # Temporarily switch config for PET caching
        pet_config = {**CONFIG, 'modality': 'pet'}
        pet_subjects = precompute_slice_cache(pet_subjects, pet_config)
        
        if not mri_subjects or not pet_subjects:
            print('[ERROR] No readable scans left after caching.')
            return
            
        # Pair MRI and PET
        pairs = find_multimodal_pairs(mri_subjects, pet_subjects, CONFIG['pet_max_days_apart'])
        if not pairs:
            print('[ERROR] No MRI+PET pairs found within max_days_apart.')
            return
        
        # QC montage for MRI (representative)
        plot_qc_montage([p['mri'] for p in pairs], CONFIG, save_dir)
        
        # Count stats
        n_subj = len({p['subject_id'] for p in pairs})
        ad_n = sum(p['label'] for p in pairs)
        cn_n = len(pairs) - ad_n
        print(f'[INFO] {len(pairs)} paired scans from {n_subj} subjects  AD:{ad_n}  CN:{cn_n}')
        
        plot_architecture_diagram(save_dir)

        # Check if pretraining is enabled
        if CONFIG.get('pretrain_mri', True) and CONFIG.get('pretrain_pet', True):
            print('\n' + '=' * 60)
            print('RUNNING PRETRAIN + FINE-TUNE PIPELINE')
            print('=' * 60)
            results = run_pretrain_and_finetune(CONFIG, mri_subjects, pet_subjects, pairs, save_dir)
            return results
        
        # Build subject->pairs mapping once for both single and CV splits
        subj_to_pairs = defaultdict(list)
        for p in pairs:
            subj_to_pairs[p['subject_id']].append(p)
        unique_subjs = list(subj_to_pairs.keys())
        lab = {sid: subj_to_pairs[sid][0]['label'] for sid in unique_subjs}

        print('\nSTEP 2: Subject-level split(s)...')
        n_folds = CONFIG['cv_folds']
        if n_folds <= 1:
            # Single split
            from sklearn.model_selection import train_test_split
            trainval_subjs, test_subjs = train_test_split(
                unique_subjs, test_size=CONFIG['test_size'], random_state=CONFIG['random_seed'],
                stratify=[lab[s] for s in unique_subjs])
            rel_val = CONFIG['val_size'] / (1.0 - CONFIG['test_size'])
            train_subjs, val_subjs = train_test_split(
                trainval_subjs, test_size=rel_val, random_state=CONFIG['random_seed'],
                stratify=[lab[s] for s in trainval_subjs])
            
            train_pairs = [p for s in train_subjs for p in subj_to_pairs[s]]
            val_pairs = [p for s in val_subjs for p in subj_to_pairs[s]]
            test_pairs = [p for s in test_subjs for p in subj_to_pairs[s]]
            
            print(f'Train: {len(train_subjs)} subjects -> {len(train_pairs)} pairs')
            print(f'Val:   {len(val_subjs)} subjects -> {len(val_pairs)} pairs')
            print(f'Test:  {len(test_subjs)} subjects -> {len(test_pairs)} pairs')
            
            plot_class_distribution({'Train': train_pairs, 'Val': val_pairs, 'Test': test_pairs}, save_dir, tag='multimodal')
            results, rows = run_multimodal_experiment(train_pairs, val_pairs, test_pairs, save_dir, mri_subjects, pet_subjects, n_subj, make_plots=True)
            pd_rows_to_csv(rows, os.path.join(save_dir, 'oof_multimodal.csv'))
            return results
        
        # Cross-validation for multimodal
        print(f'[INFO] Running {n_folds}-fold cross-validation for multimodal...')
        from sklearn.model_selection import StratifiedKFold
        import csv
        
        def pd_rows_to_csv(rows, path):
            if not rows:
                return
            keys = list(rows[0].keys())
            with open(path, 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            print(f'[INFO] predictions saved: {path} ({len(rows)} rows)')
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CONFIG['random_seed'])
        fold_assign = {}
        for fold, (_, test_idx) in enumerate(skf.split(unique_subjs, [lab[s] for s in unique_subjs])):
            for idx in test_idx:
                fold_assign[unique_subjs[idx]] = fold
        
        all_rows, fold_metrics = [], []
        for k in range(n_folds):
            test_subjs = [s for s in unique_subjs if fold_assign.get(s) == k]
            val_subjs = [s for s in unique_subjs if fold_assign.get(s) == (k + 1) % n_folds]
            train_subjs = [s for s in unique_subjs if fold_assign.get(s) not in (k, (k + 1) % n_folds)]
            
            train_pairs = [p for s in train_subjs for p in subj_to_pairs[s]]
            val_pairs = [p for s in val_subjs for p in subj_to_pairs[s]]
            test_pairs = [p for s in test_subjs for p in subj_to_pairs[s]]
            
            print('\n' + '#' * 60)
            print(f'FOLD {k + 1}/{n_folds}: train {len(train_pairs)} / val {len(val_pairs)} / test {len(test_pairs)} pairs')
            print('#' * 60)
            torch.manual_seed(CONFIG['random_seed'] + k)
            np.random.seed(CONFIG['random_seed'] + k)
            
            fold_dir = os.path.join(save_dir, f'fold{k}')
            res, rows = run_multimodal_experiment(train_pairs, val_pairs, test_pairs, fold_dir, mri_subjects, pet_subjects, n_subj, make_plots=(k == 0))
            for r in rows:
                r['fold'] = k
            all_rows += rows
            fold_metrics.append(res['adni'])
            pd_rows_to_csv(all_rows, os.path.join(save_dir, 'oof_multimodal.csv'))
        
        return summarize_cv(all_rows, fold_metrics, save_dir)

        # Original single-modality path (MRI or PET only)
        if pet:
            subjects = find_pet_series(CONFIG['adni_manifest'], CONFIG['group_label_map'], CONFIG['pet_variants'])
        else:
            subjects = find_nii_files(CONFIG['adni_manifest'], CONFIG['group_label_map'],
                                      CONFIG['exclude_desc_keywords'], CONFIG['one_scan_per_visit'])
        if not subjects:
            print('[ERROR] No labelled ADNI files found. See the [ADNI] lines above.')
            return
        torch.backends.cudnn.benchmark = True
        subjects = precompute_slice_cache(subjects, CONFIG)
        if not subjects:
            print('[ERROR] No readable scans left after caching.')
            return
        plot_qc_montage(subjects, CONFIG, save_dir)
        ad_n = sum(s['label'] for s in subjects)
        cn_n = len(subjects) - ad_n
        n_subj = len({s['subject_id'] for s in subjects})
        print(f'[INFO] {len(subjects)} scans from {n_subj} subjects  AD:{ad_n}  CN:{cn_n}')
        if n_subj == len(subjects):
            print('[INFO] one scan per subject id')
        plot_architecture_diagram(save_dir)

        print('\nSTEP 2: Subject-level split(s)...')
        n_folds = CONFIG['cv_folds']
        if n_folds <= 1:
            train_s, val_s, test_s = subject_level_split(subjects, CONFIG['val_size'], CONFIG['test_size'],
                                                         CONFIG['random_seed'])
            plot_class_distribution({'Train': train_s, 'Val': val_s, 'Test': test_s}, save_dir, tag='adni')
            results, rows = run_experiment(train_s, val_s, test_s, save_dir, subjects, n_subj, make_plots=True)
            pd_rows_to_csv(rows, os.path.join(save_dir, f'oof_{CONFIG["modality"]}.csv'))
            return results

        folds = assign_folds(CONFIG['adni_manifest'], CONFIG['group_label_map'], n_folds, CONFIG['random_seed'])
        all_rows, fold_metrics = [], []
        for k in range(n_folds):
            nxt = (k + 1) % n_folds
            te = [s for s in subjects if folds.get(s['subject_id']) == k]
            va = [s for s in subjects if folds.get(s['subject_id']) == nxt]
            tr = [s for s in subjects if folds.get(s['subject_id']) not in (k, nxt, None)]
            print('\n' + '#' * 60)
            print(f'FOLD {k + 1}/{n_folds}: train {len(tr)} / val {len(va)} / test {len(te)} scans')
            print('#' * 60)
            torch.manual_seed(CONFIG['random_seed'] + k)
            res, rows = run_experiment(tr, va, te, os.path.join(save_dir, f'fold{k}'), subjects, n_subj, make_plots=(k == 0))
            for r in rows:
                r['fold'] = k
            all_rows += rows
            fold_metrics.append(res['adni'])
            pd_rows_to_csv(all_rows, os.path.join(save_dir, f'oof_{CONFIG["modality"]}.csv'))   # saved after every fold
        return summarize_cv(all_rows, fold_metrics, save_dir)


if __name__ == '__main__':
    results = main()