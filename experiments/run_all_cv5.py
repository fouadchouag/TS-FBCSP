"""
CV5 — ALL 8 METHODS — Multi-Dataset Version
============================================
Filter bank: 4th-order Butterworth zero-phase IIR (scipy sosfiltfilt).
Applied uniformly to all methods for fair comparison.

Usage:
  python experiments/run_all_cv5.py --dataset bciciv2a --data_path data/bbci2a
  python experiments/run_all_cv5.py --dataset physionet --data_path data/physionet --n_classes 3
  python experiments/run_all_cv5.py --dataset physionet --data_path data/physionet --methods csp,tsfbcsp
"""

import sys, os, csv, time, argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import load_dataset
from features.tsfbcsp   import TSFBCSP
from features.csp       import CSPFeatureExtractor
from features.rcsp      import RCSPFeatureExtractor
from features.fbcsp     import FBCSPFeatureExtractor
from features.acmcsp    import ACMCSPFeatureExtractor
from features.fbacmcsp  import FBACMCSP as FBACMCSPFeatureExtractor
from features.fbrcspra  import FBRCSPRAFeatureExtractor
from features.riemann   import RiemannMDMClassifier

# ── Args ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset',   default='bciciv2a', choices=['bciciv2a','physionet'])
parser.add_argument('--data_path', default='data/bbci2a')
parser.add_argument('--n_classes', default=3, type=int, choices=[3,4])
parser.add_argument('--n_folds',   default=5, type=int)
parser.add_argument('--methods',   default='all')
parser.add_argument('--max_train_per_subj', default=0, type=int,
                    help='Max training trials per subject within each fold (0=use all). '
                         'Recommended: 30 for PhysioNet.')
args = parser.parse_args()
if args.dataset == 'bciciv2a':
    args.n_classes = 4

results_dir = os.path.join("results", args.dataset, "cv5")
os.makedirs(results_dir, exist_ok=True)

# ── Butterworth bandpass 8-30 Hz (for single-band methods) ────────
_sos_bp = butter(4, [8/125, 30/125], btype='band', output='sos')

def _bp(X):
    """4th-order Butterworth zero-phase 8-30 Hz — axis=-1."""
    return sosfiltfilt(_sos_bp, X, axis=-1)

# ── Method feature extractor ──────────────────────────────────────
def get_features(mname, X_tr, y_tr, X_te):
    """Returns (F_tr, F_te, y_pred_or_None)."""
    if mname == 'csp':
        m = CSPFeatureExtractor(n_components=6)
        return m.fit_transform(_bp(X_tr), y_tr), m.transform(_bp(X_te)), None
    elif mname == 'acmcsp':
        m = ACMCSPFeatureExtractor(n_components=6)
        m.fit_population(_bp(X_tr))
        return m.fit_transform(_bp(X_tr), y_tr), m.transform(_bp(X_te)), None
    elif mname == 'rcsp':
        m = RCSPFeatureExtractor(n_components=6)
        return m.fit_transform(_bp(X_tr), y_tr), m.transform(_bp(X_te)), None
    elif mname == 'mdm':
        m = RiemannMDMClassifier()
        m.fit(_bp(X_tr), y_tr)
        return None, None, m.predict(_bp(X_te))
    elif mname == 'fbcsp':
        m = FBCSPFeatureExtractor(sfreq=250, n_components=6)
        return m.fit_transform(X_tr, y_tr), m.transform(X_te), None
    elif mname == 'fbacmcsp':
        m = FBACMCSPFeatureExtractor(sfreq=250, n_components=6)
        m.fit_population(X_tr)
        return m.fit_transform(X_tr, y_tr), m.transform(X_te), None
    elif mname == 'fbrcspra':
        m = FBRCSPRAFeatureExtractor(sfreq=250, n_components=6)
        return m.fit_transform(X_tr, y_tr), m.transform(X_te), None
    elif mname == 'tsfbcsp':
        m = TSFBCSP(sfreq=250)
        return m.fit_transform(X_tr, y_tr), m.transform(X_te), None

ALL_METHODS = ['csp','acmcsp','rcsp','mdm','fbcsp','fbacmcsp','fbrcspra','tsfbcsp']
methods = ALL_METHODS if args.methods == 'all' \
          else [m.strip() for m in args.methods.split(',')]

# ── Load data ─────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"ALL METHODS CV{args.n_folds} | {args.dataset.upper()} | n_classes:{args.n_classes}")
print(f"Filter: 4th-order Butterworth IIR (scipy sosfiltfilt)")
print(f"Methods: {methods}")
print('='*60)

X_all, y_all, subject_ids = load_dataset(
    args.dataset, args.data_path, n_classes=args.n_classes)

n_subj = len(X_all)
labels = ([f"A0{i+1}" for i in range(n_subj)] if args.dataset == 'bciciv2a'
          else [f"S{sid+1:03d}" for sid in subject_ids])

# ── Run each method ───────────────────────────────────────────────
all_means = {}

for mname in methods:
    OUT = os.path.join(results_dir, f"{mname}_cv5_{args.dataset}.csv")

    done = {}
    if os.path.exists(OUT):
        with open(OUT, 'r') as f:
            for row in csv.DictReader(f):
                try: done[row['Subject']] = float(row['Mean'])
                except: pass
        if done:
            print(f"\n[{mname}] Resuming — {len(done)} subjects done")

    print(f"\n{'─'*50}")
    print(f"Method: {mname.upper()}")
    print('─'*50)

    f_out = open(OUT, 'a', newline='')
    writer = csv.writer(f_out)
    if not done:
        fold_h = [f"Fold{i+1}" for i in range(args.n_folds)]
        writer.writerow(['Subject'] + fold_h + ['Mean','Std','Time_s'])

    means = list(done.values())
    times = []
    t_m   = time.time()

    for si in range(n_subj):
        lbl = labels[si]
        if lbl in done:
            print(f"  [{si+1:3d}/{n_subj}] {lbl}: skip ({done[lbl]*100:.2f}%)")
            continue

        t0 = time.time()
        X  = X_all[si].copy()
        y  = y_all[si]

        # z-score per trial
        X = (X - X.mean(axis=2, keepdims=True)) / (X.std(axis=2, keepdims=True) + 1e-6)

        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
        fold_accs = []

        for tr, te in skf.split(X, y):
            try:
                X_tr_fold = X[tr]; y_tr_fold = y[tr]
                if args.max_train_per_subj > 0 and len(X_tr_fold) > args.max_train_per_subj:
                    rng = np.random.default_rng(42)
                    idx = rng.choice(len(X_tr_fold), args.max_train_per_subj, replace=False)
                    idx.sort()
                    X_tr_fold = X_tr_fold[idx]; y_tr_fold = y_tr_fold[idx]
                F_tr, F_te, y_pred = get_features(mname, X_tr_fold, y_tr_fold, X[te])
                if y_pred is not None:
                    acc = accuracy_score(y[te], y_pred)
                else:
                    sc = StandardScaler()
                    F_tr = sc.fit_transform(F_tr)
                    F_te = sc.transform(F_te)
                    clf = SVC(kernel='rbf', C=4, gamma='scale', random_state=42)
                    clf.fit(F_tr, y_tr_fold)
                    acc = accuracy_score(y[te], clf.predict(F_te))
            except Exception as e:
                acc = np.nan
            fold_accs.append(acc)

        elapsed = time.time() - t0
        times.append(elapsed)
        mean_acc = np.nanmean(fold_accs)
        means.append(mean_acc)

        writer.writerow([lbl] + [f'{a:.6f}' for a in fold_accs] +
                        [f'{mean_acc:.6f}', f'{np.nanstd(fold_accs):.6f}', f'{elapsed:.1f}'])
        f_out.flush()

        eta_min = ((n_subj - si - 1) * np.mean(times)) / 60
        print(f"  [{si+1:3d}/{n_subj}] {lbl}: {mean_acc*100:.2f}%  "
              f"({elapsed:.0f}s)  ETA:{eta_min:.0f}min")

    f_out.close()
    m_min = (time.time() - t_m) / 60
    all_means[mname] = np.nanmean(means)

    with open(OUT, 'a', newline='') as f:
        w = csv.writer(f)
        w.writerow([])
        w.writerow(['Mean']+['']*(args.n_folds)+[f'{np.nanmean(means):.6f}','',''])
        w.writerow(['Std'] +['']*(args.n_folds)+[f'{np.nanstd(means):.6f}', '',''])

    print(f"  → Mean:{all_means[mname]*100:.2f}%  ({m_min:.1f} min)")

# ── Summary ───────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"CV5 SUMMARY — {args.dataset.upper()}")
print(f"{'Method':12s}  {'Mean%':8s}")
print('─'*25)
for m, acc in sorted(all_means.items(), key=lambda x: x[1]):
    print(f"{m:12s}  {acc*100:.2f}%")
print('='*60)
