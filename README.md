# TWDAN: MRI + PET Alzheimer's classification on ADNI

Code for an Alzheimer's disease (AD) vs cognitively normal (CN) classifier built on ADNI structural MRI, FDG-PET and basic demographics. Each scan is reduced to three orthogonal 2D planes (axial, coronal, sagittal), encoded by the same CNN backbone per plane, fused across planes (and, in the multimodal model, across modalities), and classified.

The main entry point is `main.py`. It runs the whole pipeline: dataset inventory, slice preprocessing and caching, per-modality pretraining, multimodal fine-tuning, and evaluation.

## Results in this repo

`fusion_results.json` holds the only saved numbers, produced by `fuse_modalities.py` from the out-of-fold predictions of the single-modality 5-fold runs (`oof_mri.csv`, `oof_pet.csv`, not committed). Subject-level scores are the mean logit over each subject's scans; intervals are 95% subject-level bootstrap.

| Setting | n | AD | AUC | 95% CI | Bal. acc |
|---|---|---|---|---|---|
| MRI alone (all MRI subjects) | 609 | 254 | 0.727 | 0.687 – 0.767 | 0.658 |
| PET alone (all PET subjects) | 339 | 133 | 0.814 | 0.764 – 0.862 | 0.741 |
| MRI alone (paired subjects, ≤ 90 d) | 146 | 59 | 0.775 | 0.692 – 0.851 | 0.713 |
| PET alone (paired subjects, ≤ 90 d) | 146 | 59 | 0.838 | 0.772 – 0.900 | 0.744 |
| Fusion: average of logits | 146 | 59 | 0.855 | 0.790 – 0.913 | 0.769 |
| Fusion: stacked logistic regression (CV) | 146 | 59 | 0.862 | 0.801 – 0.920 | 0.795 |
| Any-available fusion (MRI or PET) | 702 | 304 | 0.757 | 0.720 – 0.791 | 0.686 |

Stacker weights (z_mri, z_pet): 0.278, 0.608. PET carries most of the signal, and adding MRI on top of PET helps, but the paired set is small and the intervals are wide; differences smaller than the interval widths are not evidence.

These are late-fusion results over separately trained single-modality models. The end-to-end multimodal network (`MultiModalTWDAN`) writes its own metrics to `results.json` inside the output directory at run time; those files are git-ignored and are not in the repo.

## Repo layout

| File | What it is |
|---|---|
| `main.py` | The pipeline and both models (`TWDAN`, `MultiModalTWDAN`). Single config dict at the top of the file. |
| `inspect_dataset.py` | Walks an ADNI download, reads image headers, joins Group/Sex/Age from the clinical CSV, writes `disk_manifest.csv` and `dataset_report.txt`. |
| `fuse_modalities.py` | Late fusion of MRI and PET out-of-fold predictions; writes `fusion_results.json`. |
| `Original.py` | Earlier version of the model, trained on MIRIAD with ADNI as an external validation set. Kept for reference; not used by `main.py`. |
| `disk_manifest.csv` | One row per image series found on disk (paths, shape, orientation, voxel size, DICOM geometry, group, age, sex). |
| `dataset_report.txt` | Human-readable inventory of the download: modality counts, masks, header variants, sessions per subject, MRI–PET pairing, demographics. |
| `fusion_results.json` | Output of `fuse_modalities.py` (table above). |
| `check_orientation.py`, `check_pet.py` | Small inspection utilities: NIfTI header shape/orientation per description folder, and PET DICOM series layout. |
| `add_*.py`, `update_*.py`, `fix_*.py`, `insert_multimodal.py`, `view_multimodal.py`, `find_getitem.py` | One-off scripts that edited `main.py` in place while the multimodal branch was being built. Historical scratch work; nothing imports them and they are not needed to run anything. |

## Architecture

![TWDAN architecture](architecture.png)

*Each plane gets its own encoder stack; the multimodal model fuses MRI and PET through cross-modal attention, while the single-modality runs replace the fusion head with the prototype classifier.*

## Model

**Single-modality backbone (`TWDAN`).** Three `PlaneEncoder` modules, one per plane, share no weights but have the same structure:

1. MobileNetV3-Small, ImageNet-pretrained, frozen for the first 8 epochs and then unfrozen at a low learning rate.
2. Squeeze-and-excite block over the 576 backbone channels, global average pool.
3. Linear projection to 256 features with LayerNorm, GELU and dropout.
4. `LearnableAdaptiveSliceSelector` (LASS): a small 1D conv scorer over the 5 slice embeddings produces softmax weights, and the slice features are pooled with them. The weights are kept so slice attention can be plotted.

The three plane vectors then go through:

- **DCPA** (`DeformableCrossPlaneAttention`): each plane predicts a learned offset for the plane it attends to, and the planes attend to each other pairwise with multi-head attention plus a residual and LayerNorm. Output is the 768-d concatenation.
- **FSGF** (`FrequencySpatialGatedFusion`): the 768-d vector is viewed as a 16×48 map and passed through two levels of a fixed Haar wavelet decomposition (no learned kernel, then a 1×1 conv projection), giving a frequency-stream feature. A spatial stream is a plain MLP over the same vector. A learned sigmoid gate mixes the two streams into 512 features.
- **PGC** (`PrototypeGuidedClassifier`): two learnable class prototypes, cosine similarity with a learnable temperature. The logits are the scaled similarities.

**Multimodal model (`MultiModalTWDAN`).** Two independent copies of the three-plane encoder stack, one for MRI and one for PET, each followed by its own DCPA and FSGF. The two 512-d modality vectors are passed through `CrossModalAttention` (bidirectional multi-head attention, MRI queries PET and PET queries MRI, residual on each side). A small MLP encodes the clinical vector, and MRI + PET + clinical features are concatenated and passed through a 512 → 256 MLP head to the classifier.

## Data

The code expects an ADNI download laid out as `<subject>/<description>/<date>/<image_id>/`, where MRI sessions are NIfTI files and PET sessions are DICOM series folders. `inspect_dataset.py` also needs the ADNI clinical CSV with the columns `Subject`, `Group`, `Sex`, `Age`, `Acq Date`. ADNI images and clinical tables are not redistributable: you need your own ADNI access and the CSV that comes with it.

Labels come from the `Group` column (`AD` → 1, `CN` → 0). MCI subjects are dropped. Mask and segmentation series are excluded by keyword (`MASK`, `SEGMENTATION`, `HARP`, `EPI`), and when ADNI lists several preprocessing levels of the same session, one series per subject and session date is kept, preferring the most processed version (N3, then B1-corrected).

What the current download contains, from `dataset_report.txt`:

- 3030 image series: 2274 MRI NIfTI files (446 of them masks, 1828 usable) and 756 PET DICOM series (117,050 files).
- 761 subjects on disk, 1425 in the clinical CSV (664 CSV subjects have no images).
- 1698 usable MRI sessions from 609 subjects (355 CN, 254 AD), 2.8 sessions per subject on average.
- MRI headers are heterogeneous: 4 axis orders (IPL, RAS, LAS, PIR), 29 distinct shapes, voxel sizes from 0.94 to 2.0 mm. All of it is resampled away in preprocessing.
- 300 PET sessions from 215 subjects have an MRI within 90 days (median gap 58 days).
- AD subjects are older and more often male than CN (mean age 75.4 vs 74.6). Age and sex alone carry some label signal.

The committed `disk_manifest.csv` was built on Windows and contains absolute `D:\...` paths, so it will not resolve on another machine. Regenerate it with `inspect_dataset.py` before running `main.py`.

## Preprocessing

Every scan is read once, converted to `3 × 5 × 128 × 128` uint8 slices, and cached as a small `.npy` file under `TWDAN_outputs/slice_cache/`. Training never touches the original volumes again. Cache paths are keyed by a hash of the source path and of the preprocessing parameters, so changing any preprocessing value rebuilds the cache automatically.

**MRI**

1. Load the NIfTI (first volume if 4D) and resample to RAS orientation at 1.5 mm isotropic.
2. Clip negatives, scale by the 99.5th percentile.
3. Build a head mask from the noise level in the volume corners (mean + 3σ, binary opening, largest connected component). This survives the differing field-of-view borders that N3 and N3m corrections leave behind.
4. Rescale so the median head voxel is 0.5, crop to the mask.
5. Keep only the top 150 mm of the head, which drops neck and jaw. Grad-CAM showed the model attending to the neck before this crop was added.
6. Pick 5 slices per plane by anatomical anchor rather than voxel index: axial slices 40–120 mm below the top of the head, coronal slices 30–60% of head length from the back, sagittal slices 30–70% of head width.
7. Pad each slice to a square and resize to 128×128.

**PET**

1. Read the DICOM series, sort by `ImagePositionPatient` (file names are not in slice order), apply the rescale slope and intercept.
2. Resample to 1.5 mm, transpose and flip into the same axis convention as the MRI path.
3. Gaussian smooth with an 8 mm FWHM kernel so the three PET preprocessing variants end up at a similar resolution.
4. Scale so the median brain voxel is 0.5, crop to the foreground.
5. Pick 5 slices per plane at fixed fractions of the cropped brain extent.

**Augmentation** (training only) is applied identically to all slices of a volume so the 3D geometry stays consistent: rotation ±10°, translation ±5%, scale 0.95–1.05, shear ±5°, random horizontal flip, Gaussian noise with σ = 0.02. Images are RGB-replicated and normalized with ImageNet statistics.

## Training protocol

- **Splits are subject-level.** Every scan of a subject lands in the same split, so there is no subject leakage between train, validation and test. The single-modality split additionally stratifies by label and by MRI protocol family (`MPR` vs `MT1`), because in this dataset the protocol and scan year correlate with the label.
- **5-fold cross-validation** (`cv_folds = 5`) is the default for the single-modality path: each fold's test subjects are held out, the next fold serves as validation, and a pooled out-of-fold CSV is written after every fold. Set `cv_folds = 0` for a single 70/15/15 split.
- **Pretraining then fine-tuning.** Each modality's encoders are first trained alone as a single-modality classifier on all scans of that modality (`SingleModalityClassifier`: the same three plane encoders, DCPA and FSGF, with a 512 → 256 → 2 MLP head in place of the prototype classifier), then those encoder weights initialize `MultiModalTWDAN`, which is fine-tuned on MRI–PET pairs. This is the path `main.py` takes with the default config, and it uses a single 70/15/15 split rather than cross-validation. Set `pretrain_mri` and `pretrain_pet` to `False` to reach the multimodal cross-validation branch.
- **Loss**: focal loss (γ = 2) with inverse-frequency class weights and label smoothing 0.1.
- **Optimizer**: AdamW with two parameter groups, `lr = 2e-4` for the head and `5e-6` for the backbone, weight decay 0.005, cosine annealing with warm restarts (`T_0 = 10`, `T_mult = 2`).
- **Schedule**: up to 80 epochs, batch size 16, mixed precision on CUDA, gradient clipping at 1.0, backbone BatchNorm statistics frozen while the backbone is frozen, early stopping with patience 20.
- **Model selection** is on validation balanced accuracy; the test set is evaluated once against the best checkpoint. The multimodal runs add horizontal-flip test-time averaging; the single-modality runs do not.
- **Reported breakdowns**: per-protocol (`MPR` vs `MT1`) balanced accuracy and AUC alongside the overall metrics.

Key hyperparameters live in the `CONFIG` dict at the top of `main.py`: `modality`, `multimodal`, `img_size`, `num_slices`, `batch_size`, `epochs`, `lr`, `cv_folds`, `pet_max_days_apart`, and the preprocessing block (`voxel_mm`, `head_top_mm`, `axial_depth_mm`, `coronal_frac`, `sagittal_frac`).

## Setup

Python 3.10+ with a CUDA GPU is assumed. CPU will run, slowly.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy nibabel opencv-python Pillow tqdm matplotlib seaborn scikit-learn scipy pandas pydicom
```

`pydicom` is only needed for PET. There is no `requirements.txt` in the repo yet; pin the versions you actually used before publishing.

## Running it

**1. Build the manifest from your ADNI download** (also writes `dataset_report.txt`):

```bash
python inspect_dataset.py --root "/path/to/ADNI" --csv "/path/to/clinical.csv"
```

**2. Set the manifest path** in `CONFIG['adni_manifest']`, then run the pipeline:

```bash
python main.py
```

With the defaults (`multimodal = True`, `pretrain_mri = True`, `pretrain_pet = True`) this pretrains each modality, fine-tunes the multimodal model on MRI–PET pairs, and evaluates it on a single split. Set `pretrain_mri`/`pretrain_pet` to `False` to fine-tune straight from ImageNet weights over `cv_folds` folds, or `multimodal = False` to train the single-modality model (`modality` picks `mri` or `pet`).

**3. Late fusion** of the single-modality out-of-fold predictions:

```bash
python fuse_modalities.py --mri TWDAN_outputs/oof_mri.csv --pet TWDAN_outputs_pet/oof_pet.csv --max_gap 90
```

## Outputs

Written to `TWDAN_outputs/` (or `_pet`, `_multimodal` suffix depending on the run):

- `results.json`: all test metrics, per-protocol breakdown, split sizes, trainable parameter count.
- `history.json`: per-epoch train/val loss and accuracy.
- `best_*.pth`: best checkpoint by validation balanced accuracy.
- `oof_*.csv`: out-of-fold predictions (subject, acquisition dates, label, P(AD), MRI–PET gap).
- `cv_summary.json`: pooled AUC with subject-bootstrap interval, per-fold AUC mean and standard deviation.
- Figures: `qc_slices.png` (alignment and contrast check), `architecture_diagram.png`, `class_dist_*.png`, `training_curves.png`, `confusion_matrix_*.png`, `metrics_bar_*.png`, `roc_curve_*.png`, `lass_attention_*.png` (slice attention), `prototype_tsne.png`, `gradcam_*.png` (single-modality runs).

Model checkpoints, `.npy` caches, image volumes and the output directories are git-ignored.

## Limitations

- **Clinical features are placeholders.** `MultiModalDataset` reads MMSE, CDR, APOE4 and education years with `.get(..., default)`, and `find_multimodal_pairs` only fills in age and sex. Those four inputs are therefore constant across all subjects, so the clinical encoder effectively sees age and sex only. Wiring the real values in from the clinical CSV is still to do.
- **No age/sex-only baseline.** `dataset_report.txt` notes that age and sex alone carry label signal in this cohort, so a model that receives them should be compared against an age/sex-only baseline. That baseline is not in the repo.
- **Pretraining sees the fine-tuning test subjects.** The per-modality pretraining splits are drawn independently of the fine-tuning split, so a subject in the multimodal test set may have appeared in pretraining. The fine-tuned test metrics are not from a fully held-out subject set.
- **Small paired cohort.** 146 subjects have paired predictions (an MRI and a PET within 90 days), 59 of them AD, out of the 215 subjects in the download with any MRI–PET pair inside that window. Confidence intervals on the fusion gains are wide.
- **Single seed.** One split seed (42) per configuration, no seed sweep, so no variance estimate across splits.
- **Protocol confound.** MRI protocol family and scan year correlate with the label in this download. The single-modality split stratifies on protocol family to keep the mix even, but the effect is not modelled out, and the multimodal split stratifies on label only.
- **Disabled and dead code.** MAE self-supervised pretraining is implemented but switched off (`mae_pretrain = False`) because the ViT encoder does not transfer to the MobileNet backbone. In `main()`, the single-modality block after the multimodal branch is unreachable.

## Citation

If you use this code, cite the accompanying paper:

```
[TODO: full citation, venue and year]
```

## License

[TODO: add a license before publishing.]
