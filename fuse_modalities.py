"""
fuse_modalities.py  -  does combining MRI and PET help? (late fusion of out-of-fold predictions)

Input : oof_mri.csv and oof_pet.csv written by twdan_adni.py (cv_folds = 5, same folds for both modalities, so a subject's
        MRI prediction and PET prediction both come from models that never saw that subject).
Output: a table of subject-level AUC / balanced accuracy with 95% subject-bootstrap intervals, and fusion_results.json.

Usage (PowerShell):
    py fuse_modalities.py --mri TWDAN_outputs\\oof_mri.csv --pet TWDAN_outputs_pet\\oof_pet.csv --max_gap 90
"""
import argparse, json
from datetime import date
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def parse(d):
    y, m, dd = str(d)[:10].split('-')
    return date(int(y), int(m), int(dd))


def metrics(y, p, n_boot=2000, seed=0):
    """subject-level metrics; y, p are one row per subject"""
    y = np.asarray(y)
    p = np.asarray(p)
    auc = roc_auc_score(y, p)
    bal = balanced_accuracy_score(y, p > 0.5)
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if len(set(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {'n': int(len(y)), 'AD': int(y.sum()), 'auc': float(auc), 'auc_ci95': [float(lo), float(hi)], 'bal_acc': float(bal)}


def subject_scores(df):
    """one row per subject: mean logit over that subject's scans"""
    g = df.assign(z=logit(df.prob_ad)).groupby('subject_id').agg(label=('label', 'first'), z=('z', 'mean'))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mri', required=True)
    ap.add_argument('--pet', required=True)
    ap.add_argument('--max_gap', type=int, default=90, help='max days between the MRI and PET session of a pair')
    ap.add_argument('--out', default='fusion_results.json')
    a = ap.parse_args()

    mri = pd.read_csv(a.mri, dtype={'subject_id': str})
    pet = pd.read_csv(a.pet, dtype={'subject_id': str})
    print(f'MRI: {len(mri)} scans / {mri.subject_id.nunique()} subjects     PET: {len(pet)} scans / {pet.subject_id.nunique()} subjects')

    res = {}
    # ---- each modality alone, on everything it has (subject-level: mean logit over the subject's scans)
    sm, sp = subject_scores(mri), subject_scores(pet)
    res['MRI alone (all MRI subjects)'] = metrics(sm.label.values, sigmoid(sm.z.values))
    res['PET alone (all PET subjects)'] = metrics(sp.label.values, sigmoid(sp.z.values))

    # ---- date-matched pairs: for each subject, the (PET, MRI) session pair with the smallest gap
    rows = []
    for s in set(mri.subject_id) & set(pet.subject_id):
        best = None
        for _, pr in pet[pet.subject_id == s].iterrows():
            for _, mr in mri[mri.subject_id == s].iterrows():
                gap = abs((parse(pr.acq) - parse(mr.acq)).days)
                if best is None or gap < best[0]:
                    best = (gap, pr, mr)
        if best and best[0] <= a.max_gap:
            gap, pr, mr = best
            rows.append({'subject_id': s, 'label': int(pr.label), 'z_mri': float(logit(mr.prob_ad)), 'z_pet': float(logit(pr.prob_ad)), 'gap': gap})
    pr = pd.DataFrame(rows)
    print(f'\nSubjects with a PET and an MRI session within {a.max_gap} days: {len(pr)}  (AD {int(pr.label.sum()) if len(pr) else 0})')
    if len(pr) < 20:
        print('too few pairs for a fusion estimate')
        json.dump(res, open(a.out, 'w'), indent=2)
        return
    y = pr.label.values
    res[f'MRI alone (paired subjects, <= {a.max_gap} d)'] = metrics(y, sigmoid(pr.z_mri.values))
    res[f'PET alone (paired subjects, <= {a.max_gap} d)'] = metrics(y, sigmoid(pr.z_pet.values))
    res['Fusion: average of logits'] = metrics(y, sigmoid((pr.z_mri.values + pr.z_pet.values) / 2))

    # stacked logistic regression, evaluated by repeated stratified CV over the paired subjects
    X = pr[['z_mri', 'z_pet']].values
    pooled = np.zeros(len(y))
    reps = 20
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            lr = LogisticRegression(class_weight='balanced', C=1.0).fit(X[tr], y[tr])
            pooled[te] += lr.predict_proba(X[te])[:, 1] / reps
    res['Fusion: stacked logistic regression (CV)'] = metrics(y, pooled)
    lr = LogisticRegression(class_weight='balanced', C=1.0).fit(X, y)
    res['stacker weights (z_mri, z_pet)'] = [float(v) for v in lr.coef_[0]]

    # ---- deployable version: every subject with at least one modality (mean logit of the modalities it has)
    both = sm.join(sp, how='outer', lsuffix='_m', rsuffix='_p')
    z = both[['z_m', 'z_p']].mean(axis=1)
    lab = both.label_m.fillna(both.label_p).astype(int)
    res['Any-available fusion (all subjects with MRI or PET)'] = metrics(lab.values, sigmoid(z.values))

    print('\n' + '=' * 92)
    print(f'{"":58s} {"n":>5s} {"AD":>4s} {"AUC":>6s} {"95% CI":>16s} {"bal-acc":>8s}')
    for k, v in res.items():
        if isinstance(v, dict):
            print(f'{k:58s} {v["n"]:5d} {v["AD"]:4d} {v["auc"]:6.3f} [{v["auc_ci95"][0]:.3f}, {v["auc_ci95"][1]:.3f}] {v["bal_acc"]:8.3f}')
        else:
            print(f'{k}: {v}')
    print('=' * 92)
    print('The intervals are wide (subject bootstrap, small paired set): differences smaller than the interval widths are not evidence.')
    json.dump(res, open(a.out, 'w'), indent=2)
    print('wrote', a.out)


if __name__ == '__main__':
    main()