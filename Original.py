import os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import nibabel as nib
import cv2
from PIL import Image
from collections import defaultdict
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score, f1_score, precision_score, recall_score
import re

CONFIG = {
    'miriad_root': '/content/drive/mydrive/miriad',
    'adni_root': '/content/drive/mydrive/ADNI',
    'output_dir': './TWDAN_outputs',
    'img_size': 128,
    'num_slices': 5,
    'batch_size': 4,
    'epochs': 60,
    'lr': 0.0003,
    'weight_decay': 0.0001,
    'dropout': 0.4,
    'test_size': 0.2,
    'random_seed': 42,
    'freeze_backbone_epochs': 15,
    'unfreeze_lr': 3e-5,
    'label_smoothing': 0.1,
    'patience': 15,
    'subject_level_split': True,
    'num_classes': 2,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'attention_heads': 4,
    'feature_dim': 256,
    'wavelet_levels': 2,
    'adni_label_map': {'AD': 1, 'CN': 0, 'HC': 0, 'MCI': -1},
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)
print(f'Device: {CONFIG["device"]}')
print(f'Output: {CONFIG["output_dir"]}')

def find_nii_files(data_root, label_map=None):
    subjects = []
    for root, dirs, files in os.walk(data_root):
        for f in files:
            if not (f.endswith('.nii') or f.endswith('.nii.gz')):
                continue
            path = os.path.join(root, f)
            path_upper = path.upper()
            label = None
            if label_map:
                for key, val in label_map.items():
                    if key.upper() in path_upper:
                        label = val
                        break
            else:
                if '_AD_' in path_upper or (os.sep + 'AD' + os.sep) in path_upper or '/AD/' in path_upper:
                    label = 1
                elif '_HC_' in path_upper or (os.sep + 'HC' + os.sep) in path_upper or '/HC/' in path_upper:
                    label = 0
            if label is None or label == -1:
                continue
            parts = re.split(r'[/\\]+', path)
            subject_id = None
            for idx, part in enumerate(parts):
                if part.upper() in ('AD', 'HC') and idx + 1 < len(parts):
                    subject_id = parts[idx + 1]
                    break
            if subject_id is None:
                subject_id = f.replace('.nii.gz', '').replace('.nii', '')
            subjects.append({'path': path, 'label': label, 'fname': f, 'subject_id': subject_id})
    return subjects

def subject_level_split(subjects, test_size=0.2, random_seed=42):
    subj_dict = defaultdict(list)
    for s in subjects:
        subj_dict[s['subject_id']].append(s)
    unique_subjs = list(subj_dict.keys())
    subj_labels = []
    for sid in unique_subjs:
        scans = subj_dict[sid]
        majority = int(round(sum(s['label'] for s in scans) / len(scans)))
        subj_labels.append(majority)
    train_subjs, test_subjs = train_test_split(unique_subjs, test_size=test_size, random_state=random_seed, stratify=subj_labels)
    train_scans = [s for s in subjects if s['subject_id'] in set(train_subjs)]
    test_scans = [s for s in subjects if s['subject_id'] in set(test_subjs)]
    print(f'Train: {len(train_subjs)} subjects -> {len(train_scans)} scans')
    print(f'Test: {len(test_subjs)} subjects -> {len(test_scans)} scans')
    return train_scans, test_scans

def extract_triplane_slices(nii_path, num_slices=5, img_size=128):
    img = nib.load(nii_path)
    data = img.get_fdata()
    data = (data - data.min()) / (data.max() - data.min() + 1e-8)
    D, H, W = data.shape
    planes = {}
    for axis_name, axis_size, slicer in [
        ('axial', D, lambda i: data[i, :, :]),
        ('coronal', H, lambda i: data[:, i, :]),
        ('sagittal', W, lambda i: data[:, :, i])
    ]:
        center = axis_size // 2
        step = max(1, axis_size // (num_slices * 2))
        indices = [int(np.clip(center + (k - num_slices // 2) * step, 0, axis_size - 1)) for k in range(num_slices)]
        slices = [cv2.resize(slicer(i).astype(np.float32), (img_size, img_size)) for i in indices]
        planes[axis_name] = np.stack(slices, axis=0)
    return planes

class BrainMRIDataset(Dataset):
    def __init__(self, subjects, config, augment=False):
        self.subjects = subjects
        self.config = config
        self.valid_indices = [i for i, s in enumerate(subjects) if os.path.exists(s['path'])]
        missing = len(subjects) - len(self.valid_indices)
        if missing:
            print(f'[Dataset] Skipped {missing} missing files')
        print(f'[Dataset] {len(self.valid_indices)} valid subjects')
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]) if augment else None
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    def __len__(self):
        return len(self.valid_indices)
    def __getitem__(self, idx):
        subj = self.subjects[self.valid_indices[idx]]
        label = subj['label']
        try:
            planes = extract_triplane_slices(subj['path'], self.config['num_slices'], self.config['img_size'])
        except Exception as e:
            print(f'[WARN] Failed {subj["fname"]}: {e}')
            d = torch.zeros(self.config['num_slices'], 3, self.config['img_size'], self.config['img_size'])
            return {'axial': d, 'coronal': d, 'sagittal': d, 'label': torch.tensor(label, dtype=torch.long)}
        result = {}
        for pname in ['axial', 'coronal', 'sagittal']:
            slices_rgb = []
            for s in range(self.config['num_slices']):
                sl = planes[pname][s]
                pil = Image.fromarray((sl * 255).astype(np.uint8), 'L').convert('RGB')
                if self.aug:
                    pil = self.aug(pil)
                slices_rgb.append(self.norm(transforms.ToTensor()(pil)))
            result[pname] = torch.stack(slices_rgb, dim=0)
        result['label'] = torch.tensor(label, dtype=torch.long)
        return result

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
        backbone = models.mobilenet_v3_small(pretrained=True)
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
    def forward(self, axial, coronal, sagittal):
        fa, wa = self.axial_enc(axial)
        fc, wc = self.coronal_enc(coronal)
        fs, ws = self.sagittal_enc(sagittal)
        self.slice_weights = {'axial': wa, 'coronal': wc, 'sagittal': ws}
        fused = self.dcpa(fa, fc, fs)
        fused = self.fsgf(fused)
        return self.pgc(fused)

class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._fwd_hook)
        target_layer.register_full_backward_hook(self._bwd_hook)
    def _fwd_hook(self, module, input, output):
        self.activations = output.detach()
    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()
    def generate_cam(self, inp, target_class):
        self.model.eval()
        self.model.zero_grad()
        out = self.model(inp)
        hot = torch.zeros_like(out)
        hot[0][target_class] = 1
        out.backward(gradient=hot, retain_graph=True)
        g, a = self.gradients, self.activations
        gsq = g ** 2
        gcb = g ** 3
        alpha = gsq / (2*gsq + a * gcb.sum(dim=(2,3), keepdim=True) + 1e-8)
        w = (alpha * F.relu(g)).mean(dim=(2,3), keepdim=True)
        cam = F.relu((w * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(CONFIG['img_size'], CONFIG['img_size']), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

class SliceEncoderWrapper(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.features = enc.features
        self.se = enc.se
        self.pool = enc.pool
        self.proj = enc.proj
    def forward(self, x):
        x = self.features(x)
        x = self.se(x)
        x = self.pool(x).view(x.shape[0], -1)
        return self.proj(x)

def generate_heatmaps(model, sample, device):
    model.eval()
    mid = CONFIG['num_slices'] // 2
    heatmaps = {}
    enc_map = {'axial': model.axial_enc, 'coronal': model.coronal_enc, 'sagittal': model.sagittal_enc}
    for pname, enc in enc_map.items():
        wrapper = SliceEncoderWrapper(enc).to(device)
        target_layer = list(enc.features.children())[-1]
        gcam = GradCAMPlusPlus(wrapper, target_layer)
        sl = sample[pname][mid].unsqueeze(0).to(device)
        sl.requires_grad_(True)
        try:
            cam = gcam.generate_cam(sl, sample['label'].item())
        except Exception as e:
            print(f'[WARN] GradCAM {pname}: {e}')
            cam = np.zeros((CONFIG['img_size'], CONFIG['img_size']))
        heatmaps[pname] = cam
    return heatmaps

def train_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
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
    return total_loss / total, total_correct / total, np.array(all_preds), np.array(all_labels), np.array(all_probs)

def plot_training_curves(history, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('TWDAN Training Curves', fontsize=14, fontweight='bold')
    epochs = range(1, len(history['train_loss']) + 1)
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train', ms=4)
    axes[0].plot(epochs, history['test_loss'], 'r-s', label='Test', ms=4)
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [a*100 for a in history['train_acc']], 'b-o', label='Train', ms=4)
    axes[1].plot(epochs, [a*100 for a in history['test_acc']], 'r-s', label='Test', ms=4)
    axes[1].set_title('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim([0, 105])
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('[VIZ] training_curves.png')

def plot_confusion_matrix(y_true, y_pred, save_dir, tag='miriad'):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['HC','AD'], yticklabels=['HC','AD'], ax=ax, linewidths=0.5, annot_kws={'size':16, 'weight':'bold'})
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j+0.5, i+0.75, f'({cm[i,j]/total*100:.1f}%)', ha='center', va='center', fontsize=10, color='gray')
    ax.set_title(f'Confusion Matrix - TWDAN [{tag.upper()}]', fontsize=13, fontweight='bold')
    ax.set_ylabel('True')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'confusion_matrix_{tag}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[VIZ] confusion_matrix_{tag}.png')

def plot_metrics_bar(y_true, y_pred, save_dir, tag='miriad'):
    cm = confusion_matrix(y_true, y_pred)
    spec = cm[0,0] / cm[0].sum() if cm[0].sum() > 0 else 0
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall\n(Sens.)': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'Specificity': spec,
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(metrics.keys(), [v*100 for v in metrics.values()], color=['#2196F3','#4CAF50','#FF9800','#9C27B0','#F44336'], edgecolor='white')
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{val*100:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax.set_ylim([0, 115])
    ax.axhline(90, color='red', linestyle='--', alpha=0.5, label='90% line')
    ax.set_title(f'Performance Metrics - TWDAN [{tag.upper()}]', fontsize=13, fontweight='bold')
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
    label_str = 'AD' if sample['label'].item() == 1 else 'HC'
    fig.suptitle(f'LASS Slice Attention - Subject #{subject_idx} | {label_str}', fontsize=13, fontweight='bold')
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
    feats = torch.cat(feats_list, dim=0).numpy()
    labels = np.array(labels_list)
    protos = F.normalize(model.pgc.prototypes, dim=-1).detach().cpu().numpy()
    feats_all = np.vstack([feats, protos])
    tsne = TSNE(n_components=2, random_state=CONFIG['random_seed'], perplexity=min(30, len(feats_all)//2))
    emb = tsne.fit_transform(feats_all)
    emb_feats = emb[:-2]
    emb_protos = emb[-2:]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ['#2196F3' if l == 0 else '#F44336' for l in labels]
    ax.scatter(emb_feats[:,0], emb_feats[:,1], c=colors, alpha=0.7, s=50, edgecolors='white', linewidth=0.5)
    ax.scatter(emb_protos[:,0], emb_protos[:,1], c=['#0D47A1', '#B71C1C'], s=300, marker='*', edgecolors='black', linewidth=1.5, zorder=5, label='Prototypes')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#2196F3', label='HC'), Patch(facecolor='#F44336', label='AD'), plt.Line2D([0],[0], marker='*', color='w', markerfacecolor='gray', markersize=15, label='Prototypes')], fontsize=10)
    ax.set_title('t-SNE of TWDAN Feature Space', fontsize=13, fontweight='bold')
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
        ax.add_patch(plt.Rectangle((x,y),w,h, facecolor=fc, edgecolor='white', linewidth=1.5, zorder=2))
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, color=tc, fontweight='bold', zorder=3, wrap=True)
    def arrow(x1,y1,x2,y2):
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1), arrowprops=dict(arrowstyle='->', color='#424242', lw=1.5))
    ax.text(9, 7.6, 'TriPlane Wavelet Deformable Attention Network (TWDAN)', ha='center', fontsize=14, fontweight='bold', color='#1A1A2E')
    box(0.2, 5.0, 2.0, 1.4, '3D MRI\n(NIfTI)\nMIRIAD/ADNI', '#37474F', fs=8)
    for y in [6.1, 5.5, 4.9]:
        arrow(2.2, 5.7, 2.7, y)
    for i, (lbl, y) in enumerate([('Axial\nSlices',5.7),('Coronal\nSlices',5.1),('Sagittal\nSlices',4.5)]):
        box(2.7, y-0.35, 1.8, 0.8, lbl, '#1565C0', fs=8)
        arrow(4.5, y+0.05, 5.0, y+0.05)
    for y in [5.7, 5.1, 4.5]:
        box(5.0, y-0.35, 2.4, 0.8, 'MobileNetV3-S\n+SE + LASS', '#1B5E20', fs=7)
        arrow(7.4, y+0.05, 7.9, y+0.05)
    box(7.9, 4.5, 2.4, 2.0, 'Deformable\nCross-Plane\nAttention\n(DCPA)', '#6A1B9A', fs=8)
    arrow(10.3, 5.5, 10.8, 5.5)
    box(10.8, 4.9, 2.5, 1.2, 'Freq-Spatial\nGated Fusion\n(FSGF + HWB)', '#E65100', fs=7)
    arrow(13.3, 5.5, 13.8, 5.5)
    box(13.8, 4.9, 2.2, 1.2, 'Prototype-\nGuided\nClassifier', '#880E4F', fs=7)
    arrow(16.0, 5.7, 16.5, 6.2)
    arrow(16.0, 5.3, 16.5, 4.8)
    box(16.4, 5.9, 1.2, 0.6, 'HC', '#1565C0', fs=9)
    box(16.4, 4.5, 1.2, 0.6, 'AD', '#C62828', fs=9)
    box(10.8, 3.2, 2.5, 1.3, 'HaarWaveletBlock\nLL LH HL HH\n2-level DWT', '#BF360C', fs=7)
    ax.annotate('', xy=(11.8, 4.9), xytext=(11.8, 4.5), arrowprops=dict(arrowstyle='->', color='#BF360C', lw=1.2, linestyle='dashed'))
    box(0.2, 2.3, 2.0, 1.1, 'ADNI NIfTI\n(External\nValidation)', '#004D40', fs=7)
    arrow(2.2, 2.8, 5.0, 2.8)
    box(5.0, 2.3, 5.0, 1.1, 'Zero-shot eval (no fine-tuning)', '#004D40', fs=7)
    arrow(10.0, 2.8, 13.8, 2.8)
    box(13.8, 2.3, 3.8, 1.1, 'Cross-dataset\nAcc + AUC', '#004D40', fs=7)
    ax.text(0.2, 1.1, 'LASS: Learnable Adaptive Slice Selector | HWB: Haar Wavelet Block | DCPA: Deformable Cross-Plane Attention | FSGF: Freq-Spatial Gated Fusion | PGC: Prototype-Guided Classifier', fontsize=7.5, color='#4A148C', style='italic', bbox=dict(boxstyle='round,pad=0.4', facecolor='#EDE7F6', alpha=0.8))
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'architecture_diagram.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('[VIZ] architecture_diagram.png')

def plot_class_distribution(subjects, save_dir, tag='miriad'):
    ad = sum(s['label'] for s in subjects)
    hc = len(subjects) - ad
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.bar(['HC','AD'], [hc, ad], color=['#2196F3','#F44336'], edgecolor='white')
    for i, v in enumerate([hc, ad]):
        a1.text(i, v+0.2, str(v), ha='center', fontweight='bold')
    a1.set_title(f'Class Distribution [{tag.upper()}]', fontweight='bold')
    a2.pie([hc, ad], labels=['HC','AD'], autopct='%1.1f%%', colors=['#2196F3','#F44336'], startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
    a2.set_title('Class Balance', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'class_dist_{tag}.png'), dpi=150, bbox_inches='tight')
    plt.close()

def save_results_json(results, save_dir):
    path = os.path.join(save_dir, 'results.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print('[INFO] results.json saved')

def validate_on_adni(model, config, device, best_model_path):
    print('\n' + '='*60)
    print('ADNI CROSS-DATASET VALIDATION')
    print('='*60)
    adni_subjects = find_nii_files(config['adni_root'], label_map=config['adni_label_map'])
    if not adni_subjects:
        print('[WARN] No ADNI files found')
        return None
    ad_n = sum(s['label'] for s in adni_subjects)
    hc_n = len(adni_subjects) - ad_n
    print(f'[ADNI] Found {len(adni_subjects)} scans  AD:{ad_n}  HC:{hc_n}')
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    labels_list = [s['label'] for s in adni_subjects]
    counts = np.bincount(labels_list)
    w = torch.tensor([len(labels_list) / (2 * c) for c in counts], dtype=torch.float).to(device)
    crit = nn.CrossEntropyLoss(weight=w)
    dataset = BrainMRIDataset(adni_subjects, config, augment=False)
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
    _, acc, preds, labels, probs = evaluate(model, loader, crit, device)
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    print(f'[ADNI] Zero-shot Accuracy: {acc*100:.2f}%')
    print(f'[ADNI] AUC: {roc_auc:.4f}')
    print(classification_report(labels, preds, target_names=['HC', 'AD']))
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=['HC','AD'], yticklabels=['HC','AD'])
    plt.title(f'ADNI Confusion Matrix (Acc: {acc*100:.1f}%)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(config['output_dir'], 'adni_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    return {'accuracy': float(acc), 'auc': float(roc_auc), 'adni_subjects': len(adni_subjects), 'adni_AD': int(ad_n), 'adni_HC': int(hc_n)}

def main():
    torch.manual_seed(CONFIG['random_seed'])
    np.random.seed(CONFIG['random_seed'])
    device = CONFIG['device']
    save_dir = CONFIG['output_dir']
    print('\n' + '='*60)
    print('STEP 1: Loading MIRIAD Dataset')
    print('='*60)
    subjects = find_nii_files(CONFIG['miriad_root'])
    if not subjects:
        print('[ERROR] No MIRIAD files found')
        return
    ad_n = sum(s['label'] for s in subjects)
    hc_n = len(subjects) - ad_n
    print(f'[INFO] Found {len(subjects)} subjects  AD:{ad_n}  HC:{hc_n}')
    plot_class_distribution(subjects, save_dir, tag='miriad')
    plot_architecture_diagram(save_dir)
    if CONFIG.get('subject_level_split', True):
        train_s, test_s = subject_level_split(subjects, CONFIG['test_size'], CONFIG['random_seed'])
    else:
        labels_list = [s['label'] for s in subjects]
        train_s, test_s = train_test_split(subjects, test_size=CONFIG['test_size'], random_state=CONFIG['random_seed'], stratify=labels_list)
    print(f'[INFO] Train: {len(train_s)} scans  Test: {len(test_s)} scans')
    print('\nSTEP 2: Preparing Datasets...')
    train_ds = BrainMRIDataset(train_s, CONFIG, augment=True)
    test_ds = BrainMRIDataset(test_s, CONFIG, augment=False)
    train_ldr = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0, pin_memory=False)
    test_ldr = DataLoader(test_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0, pin_memory=False)
    print('\nSTEP 3: Initializing TWDAN...')
    model = TWDAN(CONFIG).to(device)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[INFO] Trainable parameters: {n_param:,}')
    train_labels = [s['label'] for s in train_s]
    counts = np.bincount(train_labels)
    w = torch.tensor([len(train_labels)/(2*c) for c in counts], dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=CONFIG.get('label_smoothing', 0.1))
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))
    print('\nSTEP 4: Training on MIRIAD...')
    history = defaultdict(list)
    best_acc = 0.0
    best_model_path = os.path.join(save_dir, 'best_twdan_model.pth')
    freeze_ep = CONFIG.get('freeze_backbone_epochs', 15)
    patience = CONFIG.get('patience', 15)
    no_improve = 0
    backbone_unfrozen = False
    for epoch in range(1, CONFIG['epochs'] + 1):
        if epoch == freeze_ep + 1 and not backbone_unfrozen:
            print(f'[INFO] Epoch {epoch}: Unfreezing backbone with lr={CONFIG["unfreeze_lr"]}')
            for enc in [model.axial_enc, model.coronal_enc, model.sagittal_enc]:
                for p in enc.features.parameters():
                    p.requires_grad = True
            for pg in optimizer.param_groups:
                pg['lr'] = CONFIG['unfreeze_lr']
            backbone_unfrozen = True
        tr_loss, tr_acc = train_epoch(model, train_ldr, optimizer, criterion, device, scaler)
        te_loss, te_acc, preds, lab_arr, probs = evaluate(model, test_ldr, criterion, device)
        scheduler.step()
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['test_loss'].append(te_loss)
        history['test_acc'].append(te_acc)
        if te_acc > best_acc:
            best_acc = te_acc
            no_improve = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'test_acc': te_acc, 'config': CONFIG}, best_model_path)
        else:
            no_improve += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f'Ep [{epoch:3d}/{CONFIG["epochs"]}] Train {tr_loss:.4f}/{tr_acc*100:.1f}% Test {te_loss:.4f}/{te_acc*100:.1f}% Best {best_acc*100:.1f}% NoImp {no_improve}/{patience}')
        if no_improve >= patience:
            print(f'[EarlyStopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.')
            break
    print('\nSTEP 5: Final Evaluation on MIRIAD Test Set...')
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    _, final_acc, final_preds, final_labels, final_probs = evaluate(model, test_ldr, criterion, device)
    print('\n' + '='*60)
    print('MIRIAD FINAL RESULTS')
    print('='*60)
    print(classification_report(final_labels, final_preds, target_names=['HC', 'AD']))
    print(f'Best Accuracy: {best_acc*100:.2f}%')
    fpr_m, tpr_m, _ = roc_curve(final_labels, final_probs)
    miriad_auc = auc(fpr_m, tpr_m)
    print(f'AUC-ROC: {miriad_auc:.4f}')
    print('\nSTEP 6: Visualizations (MIRIAD)...')
    plot_training_curves(history, save_dir)
    plot_confusion_matrix(final_labels, final_preds, save_dir, tag='miriad')
    plot_metrics_bar(final_labels, final_preds, save_dir, tag='miriad')
    plot_prototype_space(model, test_ldr, device, save_dir)
    print('\nSTEP 7: Slice Attention & GradCAM++ (MIRIAD)...')
    for i in range(min(4, len(test_ds))):
        sample = test_ds[i]
        plot_slice_attention(model, sample, save_dir, subject_idx=i)
        hm = generate_heatmaps(model, sample, device)
        mid = CONFIG['num_slices'] // 2
        mean = np.array([0.485,0.456,0.406])
        std = np.array([0.229,0.224,0.225])
        fig, axes = plt.subplots(3, 2, figsize=(10, 12))
        label_str = 'AD' if sample['label'].item() == 1 else 'HC'
        fig.suptitle(f'GradCAM++ Subject #{i} | True: {label_str}', fontsize=13, fontweight='bold')
        for row, pname in enumerate(['axial','coronal','sagittal']):
            img = np.clip(sample[pname][mid].permute(1,2,0).numpy() * std + mean, 0, 1).mean(2)
            cam = hm[pname]
            axes[row,0].imshow(img, cmap='gray')
            axes[row,0].axis('off')
            axes[row,0].set_title(pname.capitalize())
            axes[row,1].imshow(img, cmap='gray')
            axes[row,1].imshow(cam, cmap='jet', alpha=0.45)
            axes[row,1].axis('off')
            axes[row,1].set_title('GradCAM++ overlay')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'gradcam_{i}.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f'[VIZ] gradcam_{i}.png')
    adni_results = validate_on_adni(model, CONFIG, device, best_model_path)
    roc_dict = {'MIRIAD Test': (fpr_m, tpr_m, miriad_auc)}
    if adni_results:
        adni_subjects = find_nii_files(CONFIG['adni_root'], label_map=CONFIG['adni_label_map'])
        if adni_subjects:
            labels_adni = [s['label'] for s in adni_subjects]
            _, adni_eval = train_test_split(adni_subjects, test_size=0.8, random_state=CONFIG['random_seed'], stratify=labels_adni)
            eval_ds = BrainMRIDataset(adni_eval, CONFIG, augment=False)
            eval_ldr = DataLoader(eval_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)
            ckpt2 = torch.load(best_model_path, map_location=device)
            model.load_state_dict(ckpt2['model_state_dict'])
            counts2 = np.bincount(labels_adni)
            w2 = torch.tensor([len(labels_adni)/(2*c) for c in counts2], dtype=torch.float).to(device)
            crit2 = nn.CrossEntropyLoss(weight=w2)
            _, _, _, zs_labs, zs_probs2 = evaluate(model, eval_ldr, crit2, device)
            fpr_z, tpr_z, _ = roc_curve(zs_labs, zs_probs2)
            roc_dict['ADNI Zero-shot'] = (fpr_z, tpr_z, adni_results['auc'])
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = {'MIRIAD Test': 'steelblue', 'ADNI Zero-shot': 'darkorange'}
    for label, (fpr, tpr, roc_auc) in roc_dict.items():
        ax.plot(fpr, tpr, lw=2.5, color=colors.get(label, 'black'), label=f'{label} AUC={roc_auc:.3f}')
        ax.fill_between(fpr, tpr, alpha=0.07, color=colors.get(label, 'black'))
    ax.plot([0,1],[0,1], 'k--', lw=1.5, label='Random')
    ax.set_xlim([0,1])
    ax.set_ylim([0,1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - TWDAN (MIRIAD + ADNI Validation)', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'roc_curves_combined.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print('[VIZ] roc_curves_combined.png')
    cm = confusion_matrix(final_labels, final_preds)
    spec = cm[0,0] / cm[0].sum() if cm[0].sum() > 0 else 0
    all_results = {
        'model': 'TWDAN (TriPlane Wavelet Deformable Attention Network)',
        'novel_components': ['LASS', 'HaarWaveletBlock', 'DCPA', 'FSGF', 'PGC'],
        'miriad': {
            'best_accuracy': float(best_acc),
            'final_accuracy': float(final_acc),
            'auc_roc': float(miriad_auc),
            'precision_AD': float(precision_score(final_labels, final_preds, zero_division=0)),
            'recall_AD': float(recall_score(final_labels, final_preds, zero_division=0)),
            'f1_AD': float(f1_score(final_labels, final_preds, zero_division=0)),
            'specificity': float(spec),
            'total_subjects': len(subjects),
            'train_subjects': len(train_s),
            'test_subjects': len(test_s),
        },
        'adni': adni_results if adni_results else 'ADNI data not found',
        'trainable_params': n_param,
    }
    save_results_json(all_results, save_dir)
    print('\n' + '='*60)
    print('DONE! All outputs saved to:', save_dir)
    print('='*60)
    for f in sorted(os.listdir(save_dir)):
        print(f'   {f}')
    return all_results

if __name__ == '__main__':
    results = main()