with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the main function and replace the multimodal section
# The multimodal section starts at line 2398 (if multimodal:)
# We need to replace from there to the end of the multimodal CV section (before "Original single-modality path")

start_idx = None
end_idx = None
for i, l in enumerate(lines):
    if '# Original single-modality path (MRI or PET only)' in l:
        end_idx = i
        break
if start_idx is None:
    for i, l in enumerate(lines):
        if 'if multimodal:' in l:
            start_idx = i
            break

print(f"Multimodal section from line {start_idx} to {end_idx}")

new_multimodal_main = '''    if multimodal:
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
            print('\\n' + '=' * 60)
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

        print('\\nSTEP 2: Subject-level split(s)...')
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
            
            print('\\n' + '#' * 60)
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

'''

lines[start_idx:end_idx] = [new_multimodal_main]

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Main function updated')