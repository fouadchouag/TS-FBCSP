"""
CV5 - TS-FBCSP — Multi-Dataset Version
========================================
5-fold cross-validation within each subject.
Provides within-subject upper-bound reference.

Usage:
  # BCI IV-2a
  python experiments/run_tsfbcsp_cv5.py --dataset bciciv2a --data_path data/bbci2a

  # PhysioNet
  python experiments/run_tsfbcsp_cv5.py --dataset physionet --data_path data/physionet --n_classes 3

Results: results/tsfbcsp_cv5_{dataset}.csv
"""

import sys, os, csv, time, argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import load_dataset
from features.tsfbcsp import TSFBCSP

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset',   default='bciciv2a', choices=['bciciv2a','physionet'])
parser.add_argument('--data_path', default='data/bbci2a')
parser.add_argument('--n_classes', default=3, type=int, choices=[3,4])
parser.add_argument('--n_folds',   default=5, type=int)
args = parser.parse_args()
# Auto-set n_classes for bciciv2a (always 4 classes)
if args.dataset == 'bciciv2a':
    args.n_classes = 4


results_dir = os.path.join("results", args.dataset, "cv5")
os.makedirs(results_dir, exist_ok=True)
OUT = os.path.join(results_dir, f"tsfbcsp_cv5_{args.dataset}.csv")

# ── Resume support ────────────────────────────────────────────────────────────
done = {}
if os.path.exists(OUT):
    with open(OUT, 'r') as f:
        for row in csv.DictReader(f):
            try:
                done[row['Subject']] = float(row['Mean'])
            except:
                pass
    if done:
        print(f"Resuming — {len(done)} subjects already done.")

# ── Load data ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"TS-FBCSP CV{args.n_folds} | {args.dataset.upper()} | n_classes:{args.n_classes}")
print('='*60)

X_all, y_all, subject_ids = load_dataset(
    args.dataset, args.data_path, n_classes=args.n_classes)

n_subj = len(X_all)
labels = ([f"A0{i+1}" for i in range(n_subj)] if args.dataset == 'bciciv2a'
          else [f"S{sid+1:03d}" for sid in subject_ids])

# ── CSV output ────────────────────────────────────────────────────────────────
f_out  = open(OUT, 'a', newline='')
writer = csv.writer(f_out)
if not done:
    fold_headers = [f"Fold{i+1}" for i in range(args.n_folds)]
    writer.writerow(['Subject'] + fold_headers + ['Mean', 'Std', 'Time_s'])

means = list(done.values())
times = []
t_start = time.time()

# ── CV5 loop — per subject ────────────────────────────────────────────────────
for si in range(n_subj):
    lbl = labels[si]

    if lbl in done:
        print(f"[{si+1:3d}/{n_subj}] {lbl}: skip ({done[lbl]*100:.2f}%)")
        continue

    t0 = time.time()
    X = X_all[si]
    y = y_all[si]

    # z-score per trial (same as original CV5)
    X = (X - X.mean(axis=2, keepdims=True)) / (X.std(axis=2, keepdims=True) + 1e-6)

    skf  = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    fold_accs = []

    for fold, (tr, te) in enumerate(skf.split(X, y)):
        model = TSFBCSP(sfreq=250)
        F_tr  = model.fit_transform(X[tr], y[tr])
        F_te  = model.transform(X[te])

        sc   = StandardScaler()
        F_tr = sc.fit_transform(F_tr)
        F_te = sc.transform(F_te)

        clf = SVC(kernel='rbf', C=4, gamma='scale', random_state=42)
        clf.fit(F_tr, y[tr])
        acc = accuracy_score(y[te], clf.predict(F_te))
        fold_accs.append(acc)

    elapsed = time.time() - t0
    times.append(elapsed)
    mean_acc = np.mean(fold_accs)
    std_acc  = np.std(fold_accs)
    means.append(mean_acc)

    # Save immediately
    writer.writerow([lbl] + [f'{a:.6f}' for a in fold_accs] +
                    [f'{mean_acc:.6f}', f'{std_acc:.6f}', f'{elapsed:.1f}'])
    f_out.flush()

    eta_min = ((n_subj - si - 1) * np.mean(times)) / 60
    print(f"[{si+1:3d}/{n_subj}] {lbl}: {mean_acc*100:.2f}%  "
          f"({elapsed:.0f}s)  ETA:{eta_min:.0f}min")

f_out.close()

total_min = (time.time() - t_start) / 60
print(f"\n{'='*60}")
print(f"DONE | Mean:{np.mean(means)*100:.2f}% | Std:{np.std(means)*100:.2f}%")
print(f"Total: {total_min:.1f} min | Results: {OUT}")
print('='*60)

with open(OUT, 'a', newline='') as f:
    w = csv.writer(f)
    w.writerow([])
    w.writerow(['Mean'] + ['']*(args.n_folds) + [f'{np.mean(means):.6f}', f'{np.std(means):.6f}', ''])
    w.writerow(['Std']  + ['']*(args.n_folds) + [f'{np.std(means):.6f}',  '', ''])
