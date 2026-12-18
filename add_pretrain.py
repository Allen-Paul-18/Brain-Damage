with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the main function
main_idx = None
for i, l in enumerate(lines):
    if l.strip() == 'def main():':
        main_idx = i
        break

print(f"main() at line {main_idx}")

pretrain_code = '''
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


def pretrain_single_modality(config, subjects, modality='mri', save_path=None):
    """Pretrain MRI or PET encoder on full dataset."""
    device = config['device']
    print(f'\\n{"="*60}')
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
    
    print(f'\\nStarting pretraining for {pretrain_epochs} epochs...')
    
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
    
    print(f'\\n{modality.upper()} TEST: Acc={test_acc*100:.1f}% BalAcc={test_bal*100:.1f}% AUC={test_auc:.4f}')
    print(classification_report(all_labels, all_preds, target_names=['CN', 'AD'], zero_division=0))
    
    return model.get_encoders_state_dict(), {'test_bal_acc': test_bal, 'test_auc': test_auc, 'test_acc': test_acc}


def run_pretrain_and_finetune(config, mri_subjects, pet_subjects, pairs, save_dir):
    """Full pipeline: pretrain MRI + PET, then fine-tune multimodal."""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Pretrain MRI on all 1698 scans
    mri_ckpt_path = os.path.join(save_dir, 'best_mri_pretrained.pth')
    mri_encoders, mri_metrics = pretrain_single_modality(config, mri_subjects, 'mri', mri_ckpt_path)
    
    # 2. Pretrain PET on all 437 scans
    pet_ckpt_path = os.path.join(save_dir, 'best_pet_pretrained.pth')
    pet_encoders, pet_metrics = pretrain_single_modality(config, pet_subjects, 'pet', pet_ckpt_path)
    
    # 3. Fine-tune multimodal on pairs with pretrained encoders
    print(f'\\n{"="*60}')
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
        mri_encoders, pet_encoders, make_plots=True
    )
    
    return results


def run_multimodal_experiment_with_pretrained(train_pairs, val_pairs, test_pairs, save_dir, 
                                               all_mri, all_pet, n_subj,
                                               mri_pretrained, pet_pretrained, make_plots=True):
    """Run multimodal training with pretrained encoder weights."""
    device = CONFIG['device']
    os.makedirs(save_dir, exist_ok=True)
    
    train_ds = MultiModalDataset(train_pairs, CONFIG, augment=True)
    val_ds = MultiModalDataset(val_pairs, CONFIG, augment=False)
    test_ds = MultiModalDataset(test_pairs, CONFIG, augment=False)
    train_ldr = make_loader(train_ds, CONFIG, shuffle=True)
    val_ldr = make_loader(val_ds, CONFIG, shuffle=False, workers=0)
    test_ldr = make_loader(test_ds, CONFIG, shuffle=False, workers=0)

    print('\\nSTEP 3: Initializing MultiModalTWDAN with pretrained encoders...')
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

    print('\\nSTEP 4: Fine-tuning MultiModal TWDAN...')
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

    print('\\nSTEP 5: Final Evaluation on held-out test set...')
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[INFO] Loaded best checkpoint from epoch {ckpt["epoch"]} (val bal-acc {ckpt["val_bal_acc"] * 100:.2f}%)')
    test_crit = nn.CrossEntropyLoss(weight=class_weights(
        [{'label': p['label']} for p in train_pairs], device))
    _, test_acc, test_preds, test_labels, test_probs = evaluate_multimodal(model, test_ldr, test_crit, device)

    print('\\n' + '=' * 60)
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
    print('\\n' + '=' * 60)
    print('DONE! All outputs saved to:', save_dir)
    print('=' * 60)
    for f in sorted(os.listdir(save_dir)):
        print(f'   {f}')
    rows = [{'subject_id': p['subject_id'], 'mri_acq': p['mri']['acq'], 'pet_acq': p['pet']['acq'],
             'label': int(l), 'prob_ad': float(pr), 'days_apart': p['days_apart']}
            for p, l, pr in zip(test_pairs, test_labels, test_probs)]
    return all_results, rows


'''

lines.insert(main_idx, pretrain_code)

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Pretraining functions added')