with open('main.py', 'r') as f:
    lines = f.readlines()

# Replace MultiModalDataset (lines 495-557) with fixed version
new_class = '''class MultiModalDataset(Dataset):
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

        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]) if augment else None
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        pair = self.pairs[self.valid_indices[idx]]
        label = pair['label']
        age = pair['age']
        sex = pair['sex']

        # Load MRI slices using MRI cache config
        mri_arr = np.load(cache_file(pair['mri']['path'], self.mri_config))   # (3, S, H, W) uint8
        # Load PET slices using PET cache config
        pet_arr = np.load(cache_file(pair['pet']['path'], self.pet_config))   # (3, S, H, W) uint8

        result = {}
        for p, pname in enumerate(self.PLANES):
            mri_slices = []
            pet_slices = []
            for s in range(self.config['num_slices']):
                # MRI
                pil = Image.fromarray(mri_arr[p, s]).convert('RGB')
                if self.aug:
                    pil = self.aug(pil)
                mri_slices.append(self.norm(transforms.ToTensor()(pil)))
                # PET
                pil = Image.fromarray(pet_arr[p, s]).convert('RGB')
                if self.aug:
                    pil = self.aug(pil)
                pet_slices.append(self.norm(transforms.ToTensor()(pil)))
            result[f'mri_{pname}'] = torch.stack(mri_slices, dim=0)
            result[f'pet_{pname}'] = torch.stack(pet_slices, dim=0)

        # Clinical features: age (normalized), sex (0/1)
        result['clinical'] = torch.tensor([age / 100.0, sex], dtype=torch.float32)
        result['label'] = torch.tensor(label, dtype=torch.long)
        return result


'''

lines[495:558] = [new_class]

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')