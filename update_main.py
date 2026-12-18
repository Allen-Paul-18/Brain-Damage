with open('main.py', 'r') as f:
    lines = f.readlines()

# Find the main function and replace it
start_idx = None
end_idx = None
for i, l in enumerate(lines):
    if l.strip() == 'def main():':
        start_idx = i
    if l.strip() == 'if __name__ == \'__main__\':':
        end_idx = i
        break

print(f"main() from line {start_idx} to {end_idx}")

new_main = '''def main():
    torch.manual_seed(CONFIG['random_seed'])
    np.random.seed(CONFIG['random_seed'])
    device = CONFIG['device']
    
    # Check if multimodal mode is enabled
    multimodal = CONFIG.get('multimodal', False)
    pet = CONFIG['modality'] == 'pet'
    save_dir = CONFIG['output_dir'] + ('_multimodal' if multimodal else ('_pet' if pet else ''))
    os.makedirs(save_dir, exist_ok=True)
    print(f'Modality: {CONFIG["modality"].upper()}   Multimodal: {multimodal}   outputs -> {save_dir}')

    print('\\n' + '=' * 60)
    print('STEP 1: Loading ADNI Dataset')
    print('=' * 60)
    
    if multimodal:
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

        print('\\nSTEP 2: Subject-level split(s)...')
        n_folds = CONFIG['cv_folds']
        if n_folds <= 1:
            train_pairs, val_pairs, test_pairs = subject_level_split(
                [{'subject_id': p['subject_id'], 'label': p['label'], 'desc': p['mri']['desc'], 
                  'acq': p['mri']['acq'], 'age': p['age'], 'sex': p['sex']} for p in pairs],
                CONFIG['val_size'], CONFIG['test_size'], CONFIG['random_seed'])
            
            # Convert back to pair format
            train_map = {(p['subject_id'], p['acq']): p for p in train_pairs}
            val_map = {(p['subject_id'], p['acq']): p for p in val_pairs}
            test_map = {(p['subject_id'], p['acq']): p for p in test_pairs}
            
            # Actually, subject_level_split returns original subjects, need to map
            # Let's just split pairs by subject_id
            subj_to_pairs = defaultdict(list)
            for p in pairs:
                subj_to_pairs[p['subject_id']].append(p)
            unique_subjs = list(subj_to_pairs.keys())
            lab = {sid: subj_to_pairs[sid][0]['label'] for sid in unique_subjs}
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
        
        # Cross-validation for multimodal (not implemented yet)
        print('[WARN] Cross-validation not yet implemented for multimodal, using single fold')
        # Fall through to single fold
        train_pairs = [p for s in train_subjs for p in subj_to_pairs[s]]
        val_pairs = [p for s in val_subjs for p in subj_to_pairs[s]]
        test_pairs = [p for s in test_subjs for p in subj_to_pairs[s]]
        plot_class_distribution({'Train': train_pairs, 'Val': val_pairs, 'Test': test_pairs}, save_dir, tag='multimodal')
        results, rows = run_multimodal_experiment(train_pairs, val_pairs, test_pairs, save_dir, mri_subjects, pet_subjects, n_subj, make_plots=True)
        pd_rows_to_csv(rows, os.path.join(save_dir, 'oof_multimodal.csv'))
        return results
    
    else:
        # Original single-modality path (MRI or PET only)
        if pet:
            subjects = find_pet_series(CONFIG['adni_manifest'], CONFIG['group_label_map'], CONFIG['pet_variants'])
        else:
            subjects = find_nii_files(CONFIG['adni_manifest'], CONFIG['group_label_map'],
                                      CONFIG['exclude_desc_keywords'], CONFIG['one_scan_per_visit'])
        if not subjects:
            print('[ERROR] No labelled ADNI files found. See the [ADNI] lines above.')
            return
        torch.backends.cudnn.benchmark = True
        subjects = precompute_slice_cache(subjects, CONFIG)
        if not subjects:
            print('[ERROR] No readable scans left after caching.')
            return
        plot_qc_montage(subjects, CONFIG, save_dir)
        ad_n = sum(s['label'] for s in subjects)
        cn_n = len(subjects) - ad_n
        n_subj = len({s['subject_id'] for s in subjects})
        print(f'[INFO] {len(subjects)} scans from {n_subj} subjects  AD:{ad_n}  CN:{cn_n}')
        if n_subj == len(subjects):
            print('[INFO] one scan per subject id')
        plot_architecture_diagram(save_dir)

        print('\\nSTEP 2: Subject-level split(s)...')
        n_folds = CONFIG['cv_folds']
        if n_folds <= 1:
            train_s, val_s, test_s = subject_level_split(subjects, CONFIG['val_size'], CONFIG['test_size'],
                                                         CONFIG['random_seed'])
            plot_class_distribution({'Train': train_s, 'Val': val_s, 'Test': test_s}, save_dir, tag='adni')
            results, rows = run_experiment(train_s, val_s, test_s, save_dir, subjects, n_subj, make_plots=True)
            pd_rows_to_csv(rows, os.path.join(save_dir, f'oof_{CONFIG["modality"]}.csv'))
            return results

        folds = assign_folds(CONFIG['adni_manifest'], CONFIG['group_label_map'], n_folds, CONFIG['random_seed'])
        all_rows, fold_metrics = [], []
        for k in range(n_folds):
            nxt = (k + 1) % n_folds
            te = [s for s in subjects if folds.get(s['subject_id']) == k]
            va = [s for s in subjects if folds.get(s['subject_id']) == nxt]
            tr = [s for s in subjects if folds.get(s['subject_id']) not in (k, nxt, None)]
            print('\\n' + '#' * 60)
            print(f'FOLD {k + 1}/{n_folds}: train {len(tr)} / val {len(va)} / test {len(te)} scans')
            print('#' * 60)
            torch.manual_seed(CONFIG['random_seed'] + k)
            res, rows = run_experiment(tr, va, te, os.path.join(save_dir, f'fold{k}'), subjects, n_subj, make_plots=(k == 0))
            for r in rows:
                r['fold'] = k
            all_rows += rows
            fold_metrics.append(res['adni'])
            pd_rows_to_csv(all_rows, os.path.join(save_dir, f'oof_{CONFIG["modality"]}.csv'))   # saved after every fold
        return summarize_cv(all_rows, fold_metrics, save_dir)


'''

# Replace lines from start_idx to end_idx
lines[start_idx:end_idx] = [new_main]

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')