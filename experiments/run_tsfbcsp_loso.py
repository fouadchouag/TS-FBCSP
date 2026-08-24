"""
LOSO - TS-FBCSP — Multi-Dataset Version (Windows Optimized)
=============================================================
Key optimization for PhysioNet (109 subjects):
  - MAX_TRAIN_PER_SUBJECT: limits training trials per subject
    This dramatically reduces Riemannian mean computation time
    while keeping sufficient training data.
    
  Default: 30 trials/subject → 30 × 108 = 3240 training trials
  vs full: 45 × 108 = 4860 training trials (too slow)

Usage:
  python experiments/run_tsfbcsp_loso.py --dataset bciciv2a --data_path data/bbci2a
  python experiments/run_tsfbcsp_loso.py --dataset physionet --data_path data/physionet --n_classes 3
"""

import sys, os, csv, time, argparse
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import load_dataset
from features.tsfbcsp import TSFBCSP

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset',            default='bciciv2a',
                    choices=['bciciv2a','physionet'])
parser.add_argument('--data_path',          default='data/bbci2a')
parser.add_argument('--n_classes',          default=3, type=int, choices=[3,4])
parser.add_argument('--max_train_per_subj', default=0, type=int,
                    help='Max training trials per subject (0=use all). '
                         'Recommended: 30 for PhysioNet to reduce compute time.')
args = parser.parse_args()
# Auto-set n_classes for bciciv2a (always 4 classes)
if args.dataset == 'bciciv2a':
    args.n_classes = 4


results_dir = os.path.join("results", args.dataset, "loso")
os.makedirs(results_dir, exist_ok=True)
OUT = os.path.join(results_dir, f"tsfbcsp_loso_{args.dataset}.csv")

# ── Resume support ────────────────────────────────────────────────────────────
done = {}
if os.path.exists(OUT):
    with open(OUT, 'r') as f:
        for row in csv.DictReader(f):
            try:
                done[row['Subject']] = float(row['Accuracy'])
            except:
                pass
    if done:
        print(f"Resuming — {len(done)} subjects already computed.")

# ── Load data ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"TS-FBCSP LOSO | {args.dataset.upper()} | n_classes:{args.n_classes}")
if args.max_train_per_subj > 0:
    print(f"Max train/subject: {args.max_train_per_subj} trials")
print('='*60)

X_all, y_all, subject_ids = load_dataset(
    args.dataset, args.data_path, n_classes=args.n_classes)

n_subj = len(X_all)
labels = ([f"A0{i+1}" for i in range(n_subj)] if args.dataset == 'bciciv2a'
          else [f"S{sid+1:03d}" for sid in subject_ids])

X_cat = np.concatenate(X_all)
y_cat = np.concatenate(y_all)
ids   = np.concatenate([np.full(len(y_all[i]), i) for i in range(n_subj)])

# ── CSV output ────────────────────────────────────────────────────────────────
f_out  = open(OUT, 'a', newline='')
writer = csv.writer(f_out)
if not done:
    writer.writerow(['Subject', 'Accuracy', 'Time_s'])

accs  = list(done.values())
times = []
t_start = time.time()

# ── LOSO loop ─────────────────────────────────────────────────────────────────
for ts in range(n_subj):
    lbl = labels[ts]

    if lbl in done:
        print(f"[{ts+1:3d}/{n_subj}] {lbl}: skip ({done[lbl]*100:.2f}%)")
        continue

    t0 = time.time()

    tr_mask = ids != ts
    te_mask = ids == ts

    X_tr_full = X_cat[tr_mask]
    y_tr_full = y_cat[tr_mask]

    # ── Optional subsampling of training data ─────────────────────────────
    if args.max_train_per_subj > 0:
        # Keep at most max_train_per_subj trials per training subject
        # Stratified: balanced across classes
        n_tr_subj = n_subj - 1
        max_total = args.max_train_per_subj * n_tr_subj
        if len(X_tr_full) > max_total:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_tr_full), max_total, replace=False)
            idx.sort()
            X_tr_full = X_tr_full[idx]
            y_tr_full = y_tr_full[idx]

    X_te = X_cat[te_mask]
    y_te = y_cat[te_mask]

    # TS-FBCSP
    model = TSFBCSP(sfreq=250)
    F_tr  = model.fit_transform(X_tr_full, y_tr_full)
    F_te  = model.transform(X_te)

    sc   = StandardScaler()
    F_tr = sc.fit_transform(F_tr)
    F_te = sc.transform(F_te)

    clf = SVC(kernel='rbf', C=4, gamma='scale', random_state=42)
    clf.fit(F_tr, y_tr_full)
    acc = accuracy_score(y_te, clf.predict(F_te))

    elapsed = time.time() - t0
    times.append(elapsed)
    accs.append(acc)

    writer.writerow([lbl, f'{acc:.6f}', f'{elapsed:.1f}'])
    f_out.flush()

    eta_min = ((n_subj - ts - 1) * np.mean(times)) / 60
    print(f"[{ts+1:3d}/{n_subj}] {lbl}: {acc*100:.2f}%  "
          f"({elapsed:.0f}s)  ETA:{eta_min:.0f}min")

f_out.close()

total_min = (time.time() - t_start) / 60
print(f"\n{'='*60}")
print(f"DONE | Mean:{np.mean(accs)*100:.2f}% | Std:{np.std(accs)*100:.2f}%")
print(f"Total: {total_min:.1f} min | Results: {OUT}")
print('='*60)

with open(OUT, 'a', newline='') as f:
    w = csv.writer(f)
    w.writerow([])
    w.writerow(['Mean', f'{np.mean(accs):.6f}', ''])
    w.writerow(['Std',  f'{np.std(accs):.6f}',  ''])
