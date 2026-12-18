with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the line after TWDAN class ends (after forward method, around line 733)
insert_idx = None
for i, l in enumerate(lines):
    if 'def set_backbone_bn_eval' in l:
        insert_idx = i
        break

print(f"Inserting at line {insert_idx}")

multimodal_model = '''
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
        self.mri_pet_attention = CrossModalAttention(fd, config['attention_heads'])
        
        # Deformable cross-plane attention within each modality
        self.mri_dcpa = DeformableCrossPlaneAttention(fd, config['attention_heads'])
        self.pet_dcpa = DeformableCrossPlaneAttention(fd, config['attention_heads'])
        
        # Frequency-spatial gated fusion
        self.mri_fsgf = FrequencySpatialGatedFusion(fd * 3, 512, config['wavelet_levels'])
        self.pet_fsgf = FrequencySpatialGatedFusion(fd * 3, 512, config['wavelet_levels'])
        
        # Clinical feature encoder
        self.clinical_encoder = nn.Sequential(
            nn.Linear(2, 64),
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


'''

lines.insert(insert_idx, multimodal_model)

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')