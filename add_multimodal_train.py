with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the line after evaluate function ends (before run_experiment)
insert_idx = None
for i, l in enumerate(lines):
    if 'def run_experiment' in l:
        insert_idx = i
        break

print(f"Inserting at line {insert_idx}")

multimodal_train = '''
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


def evaluate_multimodal(model, loader, criterion, device):
    model.eval()
    total_loss = total_correct = total = 0
    all_preds = []
    all_labels = []
    all_probs = []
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
            with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                out = model(mri_axial, mri_coronal, mri_sagittal,
                            pet_axial, pet_coronal, pet_sagittal,
                            clinical)
                loss = criterion(out, labels)
            total_loss += loss.item() * labels.size(0)
            preds = out.argmax(1)
            total_correct += (preds == labels).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(F.softmax(out, dim=1)[:, 1].cpu().numpy())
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

    print(f'\\nSTEP 3: Initializing MultiModalTWDAN...')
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

    print('\\nSTEP 4: Training MultiModal TWDAN (model selection on validation set)...')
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

    print('\\nSTEP 5: Final Evaluation on held-out test set...')
    ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[INFO] Loaded best checkpoint from epoch {ckpt["epoch"]} (val bal-acc {ckpt["val_bal_acc"] * 100:.2f}%)')
    test_crit = nn.CrossEntropyLoss(weight=class_weights(
        [{'label': p['label']} for p in train_pairs], device))
    _, test_acc, test_preds, test_labels, test_probs = evaluate_multimodal(model, test_ldr, test_crit, device)

    print('\\n' + '=' * 60)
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
    print('\\n' + '=' * 60)
    print('DONE! All outputs saved to:', save_dir)
    print('=' * 60)
    for f in sorted(os.listdir(save_dir)):
        print(f'   {f}')
    rows = [{'subject_id': p['subject_id'], 'mri_acq': p['mri']['acq'], 'pet_acq': p['pet']['acq'],
             'label': int(l), 'prob_ad': float(p), 'days_apart': p['days_apart']}
            for p, l, pr in zip(test_pairs, test_labels, test_probs)]
    return all_results, rows


'''

lines.insert(insert_idx, multimodal_train)

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')