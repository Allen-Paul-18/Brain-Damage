with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the BrainMRIDataset class definition
class_idx = None
for i, l in enumerate(lines):
    if 'class BrainMRIDataset(Dataset):' in l:
        class_idx = i
        break

print(f"BrainMRIDataset at line {class_idx}")

# Add 3D augmentation class before BrainMRIDataset
aug_class = '''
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


'''

lines.insert(class_idx, aug_class)

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')