with open('main.py', 'r') as f:
    lines = f.readlines()

# Find and replace BrainMRIDataset class
start_idx = None
end_idx = None
for i, l in enumerate(lines):
    if 'class BrainMRIDataset(Dataset):' in l:
        start_idx = i
    if start_idx is not None and i > start_idx and 'class ' in l and 'BrainMRIDataset' not in l:
        end_idx = i
        break

print(f"BrainMRIDataset from line {start_idx} to {end_idx}")

new_brain_dataset = '''class BrainMRIDataset(Dataset):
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



'''

lines[start_idx:end_idx] = [new_brain_dataset]

with open('main.py', 'w') as f:
    f.writelines(lines)
print('BrainMRIDataset updated')