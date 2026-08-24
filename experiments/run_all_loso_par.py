"""
LOSO — ALL 8 METHODS — Multi-Dataset Optimized Version
=======================================================
Filter bank: 4th-order Butterworth zero-phase IIR (scipy sosfiltfilt).
Applied uniformly to all methods for fair comparison.

Usage:
  python experiments/run_all_loso.py --dataset bciciv2a --data_path data/bbci2a
  python experiments/run_all_loso.py --dataset physionet --data_path data/physionet --n_classes 3
  python experiments/run_all_loso.py --dataset physionet --data_path data/physionet --methods csp,tsfbcsp
"""

import sys, os, csv, time, argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from joblib import Parallel, delayed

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
parser.add_argument('--n_jobs',    default=-1, type=int)
parser.add_argument('--parallel_subjects', default=1, type=int,
                    help='Subjects to process in parallel (default=1=sequential). '
                         'Use 2,4,8. WARNING: RAM multiplies.')
parser.add_argument('--methods',   default='all',
                    help="Comma-separated: csp,acmcsp,rcsp,mdm,fbcsp,fbacmcsp,fbrcspra,tsfbcsp")
parser.add_argument('--max_train_per_subj', default=0, type=int,
                    help='Max training trials per subject (0=use all). '
                         'Recommended: 30 for PhysioNet.')
args = parser.parse_args()
if args.dataset == 'bciciv2a':
    args.n_classes = 4

results_dir = os.path.join("results", args.dataset, "loso")
os.makedirs(results_dir, exist_ok=True)

# ── Butterworth bandpass 8-30 Hz (for single-band methods) ────────
_sos_bp = butter(4, [8/125, 30/125], btype='band', output='sos')

def _bandpass(X):
    """4th-order Butterworth zero-phase 8-30 Hz — axis=-1."""
    return sosfiltfilt(_sos_bp, X, axis=-1)

# ── Method runners ────────────────────────────────────────────────
def run_csp(X_tr, y_tr, X_te, n_jobs):
    X_tr_f = _bandpass(X_tr); X_te_f = _bandpass(X_te)
    m = CSPFeatureExtractor(n_components=6)
    return m.fit_transform(X_tr_f, y_tr), m.transform(X_te_f), True

def run_acmcsp(X_tr, y_tr, X_te, n_jobs):
    X_tr_f = _bandpass(X_tr); X_te_f = _bandpass(X_te)
    m = ACMCSPFeatureExtractor(n_components=6)
    m.fit_population(X_tr_f)
    return m.fit_transform(X_tr_f, y_tr), m.transform(X_te_f), True

def run_rcsp(X_tr, y_tr, X_te, n_jobs):
    X_tr_f = _bandpass(X_tr); X_te_f = _bandpass(X_te)
    m = RCSPFeatureExtractor(n_components=6)
    return m.fit_transform(X_tr_f, y_tr), m.transform(X_te_f), True

def run_mdm(X_tr, y_tr, X_te, n_jobs):
    X_tr_f = _bandpass(X_tr); X_te_f = _bandpass(X_te)
    m = RiemannMDMClassifier()
    m.fit(X_tr_f, y_tr)
    return None, None, False, m.predict(X_te_f)

def run_fbcsp(X_tr, y_tr, X_te, n_jobs):
    m = FBCSPFeatureExtractor(sfreq=250, n_components=6, n_jobs=n_jobs)
    return m.fit_transform(X_tr, y_tr), m.transform(X_te), True

def run_fbacmcsp(X_tr, y_tr, X_te, n_jobs):
    m = FBACMCSPFeatureExtractor(sfreq=250, n_components=6)
    m.fit_population(X_tr)
    return m.fit_transform(X_tr, y_tr), m.transform(X_te), True

def run_fbrcspra(X_tr, y_tr, X_te, n_jobs):
    m = FBRCSPRAFeatureExtractor(sfreq=250, n_components=6, n_jobs=n_jobs)
    return m.fit_transform(X_tr, y_tr), m.transform(X_te), True

def run_tsfbcsp(X_tr, y_tr, X_te, n_jobs):
    m = TSFBCSP(sfreq=250, n_jobs=n_jobs)
    return m.fit_transform(X_tr, y_tr), m.transform(X_te), True

ALL = {
    'csp':      run_csp,
    'acmcsp':   run_acmcsp,
    'rcsp':     run_rcsp,
    'mdm':      run_mdm,
    'fbcsp':    run_fbcsp,
    'fbacmcsp': run_fbacmcsp,
    'fbrcspra': run_fbrcspra,
    'tsfbcsp':  run_tsfbcsp,
}
methods = list(ALL.keys()) if args.methods == 'all' \
          else [m.strip() for m in args.methods.split(',')]

# ── Load data ─────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"ALL METHODS LOSO | {args.dataset.upper()} | n_classes:{args.n_classes}")
print(f"Filter: 4th-order Butterworth IIR (scipy sosfiltfilt)")
print(f"Methods: {methods}")
print('='*60)

X_all, y_all, subject_ids = load_dataset(
    args.dataset, args.data_path, n_classes=args.n_classes)

n_subj = len(X_all)
labels = ([f"A0{i+1}" for i in range(n_subj)] if args.dataset == 'bciciv2a'
          else [f"S{sid+1:03d}" for sid in subject_ids])

X_cat = np.concatenate(X_all)
y_cat = np.concatenate(y_all)
ids   = np.concatenate([np.full(len(y_all[i]), i) for i in range(n_subj)])

# ── Run each method ───────────────────────────────────────────────
all_results = {}

for mname in methods:
    OUT = os.path.join(results_dir, f"{mname}_loso_{args.dataset}.csv")

    done = {}
    if os.path.exists(OUT):
        with open(OUT, 'r') as f:
            for row in csv.DictReader(f):
                try: done[row['Subject']] = float(row['Accuracy'])
                except: pass
        if done:
            print(f"\n[{mname}] Resuming — {len(done)} subjects done")

    print(f"\n{'─'*50}")
    print(f"Method: {mname.upper()}")
    print('─'*50)

    f_out = open(OUT, 'a', newline='')
    writer = csv.writer(f_out)
    if not done:
        writer.writerow(['Subject', 'Accuracy', 'Time_s'])

    accs  = list(done.values())
    times = []
    t_m   = time.time()

    # ── Helper: compute ONE subject (no file I/O inside) ──────────
    def compute_subject(ts):
        t0      = time.time()
        tr_mask = ids != ts
        te_mask = ids == ts
        X_tr_full = X_cat[tr_mask].copy()
        y_tr_full = y_cat[tr_mask].copy()

        if args.max_train_per_subj > 0:
            max_total = args.max_train_per_subj * (n_subj - 1)
            if len(X_tr_full) > max_total:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(X_tr_full), max_total, replace=False)
                idx.sort()
                X_tr_full = X_tr_full[idx]
                y_tr_full = y_tr_full[idx]
        try:
            out = ALL[mname](X_tr_full, y_tr_full, X_cat[te_mask], args.n_jobs)
            if len(out) == 4:
                _, _, _, y_pred = out
                acc = accuracy_score(y_cat[te_mask], y_pred)
            else:
                F_tr, F_te, _ = out
                sc = StandardScaler()
                F_tr = sc.fit_transform(F_tr)
                F_te = sc.transform(F_te)
                clf = SVC(kernel='rbf', C=4, gamma='scale', random_state=42)
                clf.fit(F_tr, y_tr_full)
                acc = accuracy_score(y_cat[te_mask], clf.predict(F_te))
        except Exception as e:
            print(f"  {labels[ts]}: ERROR — {e}")
            acc = np.nan
        return ts, acc, time.time() - t0

    # ── Subjects to process (skip already done) ───────────────────
    pending = [ts for ts in range(n_subj) if labels[ts] not in done]
    n_pending = len(pending)

    if args.parallel_subjects > 1 and n_pending > 1:
        # ── BATCH PARALLEL: process in small batches ──────────────
        batch_size = args.parallel_subjects
        completed = 0
        for batch_start in range(0, n_pending, batch_size):
            batch = pending[batch_start:batch_start + batch_size]
            batch_results = Parallel(n_jobs=len(batch), prefer='processes')(
                delayed(compute_subject)(ts) for ts in batch
            )
            # Write results immediately after each batch
            for ts, acc, elapsed in batch_results:
                lbl = labels[ts]
                accs.append(acc)
                times.append(elapsed)
                writer.writerow([lbl, f'{acc:.6f}', f'{elapsed:.1f}'])
                f_out.flush()
                completed += 1
                done_total = n_subj - n_pending + completed
                eta_min = ((n_pending - completed) * np.mean(times)) / 60
                print(f"  [{done_total:3d}/{n_subj}] {lbl}: {acc*100:.2f}%  "
                      f"({elapsed:.0f}s)  ETA:{eta_min:.0f}min")
    else:
        # ── SEQUENTIAL fallback ───────────────────────────────────
        for ts in range(n_subj):
            lbl = labels[ts]
            if lbl in done:
                print(f"  [{ts+1:3d}/{n_subj}] {lbl}: skip ({done[lbl]*100:.2f}%)")
                continue
            _, acc, elapsed = compute_subject(ts)
            times.append(elapsed)
            accs.append(acc)
            writer.writerow([lbl, f'{acc:.6f}', f'{elapsed:.1f}'])
            f_out.flush()
            eta_min = ((n_subj - ts - 1) * np.mean(times)) / 60
            print(f"  [{ts+1:3d}/{n_subj}] {lbl}: {acc*100:.2f}%  "
                  f"({elapsed:.0f}s)  ETA:{eta_min:.0f}min")

    f_out.close()
    m_min = (time.time() - t_m) / 60
    mean_acc = np.nanmean(accs)
    all_results[mname] = mean_acc

    with open(OUT, 'a', newline='') as f:
        w = csv.writer(f)
        w.writerow([])
        w.writerow(['Mean', f'{np.nanmean(accs):.6f}', ''])
        w.writerow(['Std',  f'{np.nanstd(accs):.6f}',  ''])

    print(f"  → Mean:{mean_acc*100:.2f}%  ({m_min:.1f} min)")

# ── Final summary ─────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"FINAL SUMMARY — {args.dataset.upper()}")
print(f"{'='*60}")
print(f"{'Method':12s}  {'Mean%':8s}")
print('─'*25)
for m, acc in sorted(all_results.items(), key=lambda x: x[1]):
    print(f"{m:12s}  {acc*100:.2f}%")
print('='*60)
