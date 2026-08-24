"""
run_loso_bnci2014002.py
========================
Runner LOSO pour BNCI2014-002 — validation theorie GRI.
Meme structure que run_all_loso_fast.py.

Usage:
    python run_loso_bnci2014002.py
    python run_loso_bnci2014002.py --data_path data/bnci2014002
    python run_loso_bnci2014002.py --methods tsfbcsp,fbcsp

BNCI2014-002: 14 sujets | 15 canaux | 2 classes | 100 trials/sujet
GRI = 100/225 = 0.444  →  PREDICTION: TS-FBCSP V2 doit gagner
"""

import os, sys, io, logging, warnings, csv, time, argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
logging.root.setLevel(logging.CRITICAL)

# ── Ajouter le dossier projet au path ────────────────────────────
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Imports features (memes que run_all_loso_fast.py) ────────────
from features.tsfbcsp   import TSFBCSP
from features.csp       import CSPFeatureExtractor
from features.rcsp      import RCSPFeatureExtractor
from features.fbcsp     import FBCSPFeatureExtractor
from features.acmcsp    import ACMCSPFeatureExtractor
from features.fbacmcsp  import FBACMCSP as FBACMCSPFeatureExtractor
from features.fbrcspra  import FBRCSPRAFeatureExtractor
from features.riemann   import RiemannMDMClassifier

# ── Import loader BNCI2014-002 (meme dossier que ce script) ──────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader_bnci2014002 import load_bnci2014002

# ── Silence C-level prints ────────────────────────────────────────
import contextlib
@contextlib.contextmanager
def _silent():
    _o, _e = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try: yield
    finally:
        sys.stdout = _o
        sys.stderr = _e

# ── Args ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--data_path', default='data/bnci2014002')
parser.add_argument('--n_jobs',    default=-1, type=int)
parser.add_argument('--methods',   default='all',
    help='csp,acmcsp,rcsp,mdm,fbcsp,fbacmcsp,fbrcspra,tsfbcsp')
args = parser.parse_args()

# BNCI2014-002: toujours 2 classes, 250 Hz
N_CLASSES = 2
SFREQ     = 250

results_dir = os.path.join('results', 'bnci2014002', 'loso')
os.makedirs(results_dir, exist_ok=True)

# ── Filtre 8-30 Hz (methodes single-band) ────────────────────────
_sos_bp = butter(4, [8/125, 30/125], btype='band', output='sos')
def _bp(X): return sosfiltfilt(_sos_bp, X, axis=-1)
def _svm(): return SVC(kernel='rbf', C=4, gamma='scale', random_state=42)

# ── Runners par methode ───────────────────────────────────────────
def run_csp(Xtr, ytr, Xte, n_jobs):
    m = CSPFeatureExtractor(n_components=6)
    return m.fit_transform(_bp(Xtr), ytr), m.transform(_bp(Xte)), True

def run_acmcsp(Xtr, ytr, Xte, n_jobs):
    m = ACMCSPFeatureExtractor(n_components=6)
    m.fit_population(_bp(Xtr))
    return m.fit_transform(_bp(Xtr), ytr), m.transform(_bp(Xte)), True

def run_rcsp(Xtr, ytr, Xte, n_jobs):
    m = RCSPFeatureExtractor(n_components=6)
    return m.fit_transform(_bp(Xtr), ytr), m.transform(_bp(Xte)), True

def run_mdm(Xtr, ytr, Xte, n_jobs):
    m = RiemannMDMClassifier()
    m.fit(_bp(Xtr), ytr)
    return None, None, False, m.predict(_bp(Xte))

def run_fbcsp(Xtr, ytr, Xte, n_jobs):
    m = FBCSPFeatureExtractor(sfreq=SFREQ, n_components=6, n_jobs=n_jobs)
    return m.fit_transform(Xtr, ytr), m.transform(Xte), True

def run_fbacmcsp(Xtr, ytr, Xte, n_jobs):
    m = FBACMCSPFeatureExtractor(sfreq=SFREQ, n_components=6)
    m.fit_population(Xtr)
    return m.fit_transform(Xtr, ytr), m.transform(Xte), True

def run_fbrcspra(Xtr, ytr, Xte, n_jobs):
    m = FBRCSPRAFeatureExtractor(sfreq=SFREQ, n_components=6, n_jobs=n_jobs)
    return m.fit_transform(Xtr, ytr), m.transform(Xte), True

def run_tsfbcsp(Xtr, ytr, Xte, n_jobs):
    m = TSFBCSP(sfreq=SFREQ, n_jobs=n_jobs, n_subjects_train=n_subj-1)
    return m.fit_transform(Xtr, ytr), m.transform(Xte), True

ALL_METHODS = {
    'csp':      run_csp,
    'acmcsp':   run_acmcsp,
    'rcsp':     run_rcsp,
    'mdm':      run_mdm,
    'fbcsp':    run_fbcsp,
    'fbacmcsp': run_fbacmcsp,
    'fbrcspra': run_fbrcspra,
    'tsfbcsp':  run_tsfbcsp,
}

methods = (list(ALL_METHODS.keys()) if args.methods == 'all'
           else [m.strip() for m in args.methods.split(',')])

def _fmt(s):
    m, s = divmod(int(s), 60)
    return f"{m:02d}:{s:02d}"

# ── Chargement donnees ────────────────────────────────────────────
print(f"\n{'='*54}")
print(f"  BNCI2014-002  |  GRI=0.444  |  PREDICTION: TS-FBCSP V2")
print(f"  data_path: {args.data_path}")
print(f"{'='*54}")

with _silent():
    X_all, y_all, subject_ids = load_bnci2014002(
        args.data_path, sfreq_target=SFREQ, verbose=False)

n_subj = len(X_all)
labels = [f"S{i+1:02d}" for i in range(n_subj)]

X_cat = np.concatenate(X_all)
y_cat = np.concatenate(y_all)
ids   = np.concatenate([np.full(len(y_all[i]), i) for i in range(n_subj)])
masks = [(ids != ts, ids == ts) for ts in range(n_subj)]

print(f"  {n_subj} sujets | shape: {X_all[0].shape} | "
      f"classes: RH={sum(y_cat==0)} Feet={sum(y_cat==1)}")

# ── LOSO par methode ──────────────────────────────────────────────
SEP = "─" * 54
all_results = {}

for mname in methods:
    if mname not in ALL_METHODS:
        print(f"  Methode inconnue: {mname}")
        continue

    OUT = os.path.join(results_dir, f"{mname}_loso_bnci2014002.csv")

    # Reprendre si deja partiellement calcule
    done = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            for row in csv.DictReader(f):
                try: done[row['Subject']] = float(row['Accuracy'])
                except: pass

    print(f"\n  {SEP}")
    print(f"  {mname.upper():<12}  {'Sujet':<6} {'Accuracy':>9} {'Temps':>7} {'ETA':>9}")
    print(f"  {SEP}")

    fout   = open(OUT, 'a', newline='')
    writer = csv.writer(fout)
    if not done:
        writer.writerow(['Subject', 'Accuracy', 'Time_s'])

    accs, times = list(done.values()), []
    t_method = time.time()

    for ts in range(n_subj):
        lbl = labels[ts]

        if lbl in done:
            print(f"  {'':12}  {lbl:<6} {done[lbl]*100:>8.2f}%  {'skip':>7}")
            if done[lbl] not in accs: accs.append(done[lbl])
            continue

        t0 = time.time()
        tr_m, te_m = masks[ts]
        Xtr, ytr = X_cat[tr_m], y_cat[tr_m]
        Xte, yte = X_cat[te_m], y_cat[te_m]

        try:
            with _silent():
                out = ALL_METHODS[mname](Xtr, ytr, Xte, args.n_jobs)

            if len(out) == 4:   # MDM: retourne prediction directement
                acc = accuracy_score(yte, out[3])
            else:
                Ftr, Fte, _ = out
                sc = StandardScaler()
                Ftr = sc.fit_transform(Ftr)
                Fte = sc.transform(Fte)
                with _silent():
                    clf = _svm()
                    clf.fit(Ftr, ytr)
                acc = accuracy_score(yte, clf.predict(Fte))

        except Exception as e:
            print(f"  {'':12}  {lbl:<6}  ERREUR: {e}")
            acc = np.nan

        elapsed = time.time() - t0
        times.append(elapsed)
        accs.append(acc)
        writer.writerow([lbl, f'{acc:.6f}', f'{elapsed:.1f}'])
        fout.flush()

        remaining = n_subj - (ts + 1)
        eta = _fmt(np.mean(times) * remaining) if remaining > 0 else "--:--"
        print(f"  {'':12}  {lbl:<6} {acc*100:>8.2f}%  "
              f"{_fmt(elapsed):>7}  ETA {eta}")

    fout.close()

    mean_acc = np.nanmean(accs)
    std_acc  = np.nanstd(accs)
    all_results[mname] = mean_acc

    with open(OUT, 'a', newline='') as f:
        w = csv.writer(f)
        w.writerow([])
        w.writerow(['Mean', f'{mean_acc:.6f}', ''])
        w.writerow(['Std',  f'{std_acc:.6f}',  ''])

    print(f"  {SEP}")
    print(f"  {mname.upper():<12}  Mean={mean_acc*100:.2f}% ± {std_acc*100:.2f}%  "
          f"({(time.time()-t_method)/60:.1f} min)")

# ── Resultats finaux ──────────────────────────────────────────────
print(f"\n{'='*54}")
print(f"  RESULTATS FINAUX — BNCI2014-002")
print(f"  Chance: {100/N_CLASSES:.1f}%  |  GRI=0.444  |  14 sujets")
print(f"  {'Methode':<14} {'Accuracy':>10}")
print(f"  {'─'*28}")
for m, acc in sorted(all_results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {m:<14} {acc*100:>9.2f}%")

print()
print(f"  PREDICTION GRI: TS-FBCSP V2 > FBCSP")
if 'tsfbcsp' in all_results and 'fbcsp' in all_results:
    ok = all_results['tsfbcsp'] > all_results['fbcsp']
    diff = (all_results['tsfbcsp'] - all_results['fbcsp']) * 100
    status = f"CONFIRMEE ✓ (+{diff:.2f}pp)" if ok else f"INFIRMEE ✗ ({diff:.2f}pp)"
    print(f"  TS-FBCSP vs FBCSP: "
          f"{all_results.get('tsfbcsp',0)*100:.2f}% vs "
          f"{all_results.get('fbcsp',0)*100:.2f}%  →  {status}")
print(f"{'='*54}\n")
