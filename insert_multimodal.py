with open('main.py', 'r') as f:
    lines = f.readlines()

# Insert after line 214 (index 214)
new_func = '''def find_multimodal_pairs(mri_subjects, pet_subjects, max_days_apart=90):
    """Match MRI and PET by subject_id and date (within max_days_apart)."""
    from datetime import datetime
    def parse_date(s):
        try:
            return datetime.strptime(s[:10], '%Y-%m-%d')
        except:
            return None
    mri_by_subj = defaultdict(list)
    for s in mri_subjects:
        mri_by_subj[s['subject_id']].append(s)
    pet_by_subj = defaultdict(list)
    for s in pet_subjects:
        pet_by_subj[s['subject_id']].append(s)

    pairs = []
    for subj_id, mri_list in mri_by_subj.items():
        if subj_id not in pet_by_subj:
            continue
        pet_list = pet_by_subj[subj_id]
        for m in mri_list:
            md = parse_date(m['acq'])
            if md is None:
                continue
            best_pet = None
            best_diff = max_days_apart + 1
            for p in pet_list:
                pd = parse_date(p['acq'])
                if pd is None:
                    continue
                diff = abs((md - pd).days)
                if diff <= max_days_apart and diff < best_diff:
                    best_diff = diff
                    best_pet = p
            if best_pet:
                age = m.get('age') or m.get('age_baseline')
                sex = m.get('sex')
                if age is None or sex is None:
                    age = best_pet.get('age') or best_pet.get('age_baseline')
                    sex = best_pet.get('sex')
                pairs.append({
                    'subject_id': subj_id,
                    'mri': m,
                    'pet': best_pet,
                    'label': m['label'],
                    'age': float(age) if age is not None else 75.0,
                    'sex': 1.0 if str(sex).upper() == 'M' else 0.0,
                    'days_apart': best_diff,
                })
    print(f'[MULTIMODAL] {len(pairs)} MRI+PET paired subjects (max {max_days_apart} days apart)')
    return pairs


'''

lines.insert(215, new_func)

with open('main.py', 'w') as f:
    f.writelines(lines)
print('Done')