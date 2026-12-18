with open('main.py', 'r') as f:
    lines = f.readlines()

# Find and replace MultiModalDataset class
start_idx = None
end_idx = None
for i, l in enumerate(lines):
    if 'class MultiModalDataset(Dataset):' in l:
        start_idx = i
    if start_idx is not None and i > start_idx and 'def plot_qc_montage' in l:
        end_idx = i
        break

print(f"MultiModalDataset from line {start_idx} to {end_idx}")

new_multimodal_dataset = '''class MultiModalDataset(Dataset):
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



'''

lines[start_idx:end_idx] = [new_multimodal_dataset]

with open('main.py', 'w') as f:
    f.writelines(lines)
print('MultiModalDataset updated')