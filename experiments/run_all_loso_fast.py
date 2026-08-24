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

# ── Suppress ALL verbose output before any import ─────────────────
import os, sys, io, logging, warnings

# Silence Python warnings
warnings.filterwarnings("ignore")

# Silence all loggers (MNE, pyRiemann, sklearn, scipy…)
logging.root.setLevel(logging.CRITICAL)
for _name in [
    "mne", "mne.io", "mne.filter", "mne.preprocessing", "mne.rank",
    "mne.cov", "mne.epochs", "mne.utils",
    "pyriemann", "pyriemann.utils", "pyriemann.estimation",
    "sklearn", "sklearn.svm", "sklearn.covariance", "sklearn.utils",
    "numexpr", "scipy",
]:
    _lg = logging.getLogger(_name)
    _lg.setLevel(logging.CRITICAL)
    _lg.propagate = False

# Redirect stderr to /dev/null during imports to kill C-level prints
_real_stderr = sys.stderr
sys.stderr = open(os.devnull, "w")

import csv, time, argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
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

# Restore stderr after imports
sys.stderr.close()
sys.stderr = _real_stderr

# ── Context manager — kills any remaining stdout/stderr noise ──────
import contextlib

@contextlib.contextmanager
def _silent():
    _out, _err = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = _out
        sys.stderr = _err

# ── Args ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset',   default='bciciv2a', choices=['bciciv2a','physionet'])
parser.add_argument('--data_path', default='data/bbci2a')
parser.add_argument('--n_classes', default=3, type=int, choices=[3,4])
parser.add_argument('--n_jobs',    default=-1, type=int)
parser.add_argument('--methods',   default='all',
                    help="Comma-separated: csp,acmcsp,rcsp,mdm,fbcsp,fbacmcsp,fbrcspra,tsfbcsp")
parser.add_argument('--n_channels', default=0, type=int,
                    help='Nb canaux a utiliser (0=tous les canaux du dataset). Ex: 22 ou 64 pour physionet')
parser.add_argument('--max_train_per_subj', default=0, type=int,
                    help='Max training trials per subject (0=use all). '
                         'Recommended: 30 for PhysioNet.')
args = parser.parse_args()
if args.dataset == 'bciciv2a':
    args.n_classes = 4

# Dossier results: ajouter suffixe si n_channels specifie
_dataset_tag = args.dataset
if args.n_channels > 0:
    _dataset_tag = f"{args.dataset}_{args.n_channels}ch"
results_dir = os.path.join("results", _dataset_tag, "loso")
os.makedirs(results_dir, exist_ok=True)

# ── Butterworth bandpass 8-30 Hz (for single-band methods) ────────
_sos_bp = butter(4, [8/125, 30/125], btype='band', output='sos')

def _bandpass(X):
    return sosfiltfilt(_sos_bp, X, axis=-1)

# ── SVM builder (shared, pre-configured) ──────────────────────────
def _svm():
    return SVC(kernel='rbf', C=4, gamma='scale', random_state=42,
               cache_size=1000)          # bigger cache → faster on repeat folds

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

def run_fbcsp_pbea(X_tr, y_tr, X_te, n_jobs):
    """FBCSP Per-Band EA: alignement Riemannien par bande + CSP.
    Meilleur sur PhysioNet 22ch (GRI=0.093). Predit gagnant GRI<0.15."""
    from scipy.signal import butter, sosfiltfilt
    from scipy.linalg import eigh
    BANDS = [(8,12),(10,14),(12,16),(14,18),(16,20),
             (18,22),(20,24),(22,26),(24,30)]
    def _oas(X):
        N,C,T = X.shape
        S = np.einsum('nct,ndt->ncd',X,X)/T
        tr1 = np.trace(S,axis1=1,axis2=2)
        tr2 = np.einsum('nij,nji->n',S,S)
        mu  = tr1/C
        rn  = (1-2/C)*tr2+tr1**2
        rd  = (T+1-2/C)*(tr2-tr1**2/C)
        rho = np.clip(np.where(rd>1e-12,rn/rd,1e-4),1e-4,1.)
        return (1-rho)[:,None,None]*S+(rho*mu)[:,None,None]*np.eye(C)[None]
    def _csp_bin(Xb, y, n=6):
        covs=_oas(Xb)
        R0,R1=covs[y==0].mean(0),covs[y==1].mean(0)
        vals,vecs=eigh(R0,R0+R1)
        n2=n//2
        idx=list(range(n2))+list(range(len(vals)-n2,len(vals)))
        return vecs[:,idx]
    def _logv(Xb,W):
        return np.log(np.maximum(np.var(
            np.einsum('ij,njt->nit',W.T,Xb),axis=-1),1e-12))
    ftr,fte=[],[]
    for lo,hi in BANDS:
        nyq=125.
        sos=butter(4,[max(lo/nyq,.005),min(hi/nyq,.995)],
                   btype='band',output='sos')
        def filt(X,s=sos):
            out=np.empty_like(X)
            for i in range(0,len(X),200):
                sl=X[i:i+200].astype(np.float32)
                out[i:i+200]=sosfiltfilt(s,sl,axis=-1)
            return out
        Xb_tr=filt(X_tr); Xb_te=filt(X_te)
        covs=_oas(Xb_tr); A=covs.mean(0); A=(A+A.T)*.5
        vals,vecs=np.linalg.eigh(A)
        Wpb=vecs@np.diag(np.maximum(vals,1e-6)**-.5)@vecs.T
        Xc_tr=np.einsum('ij,njt->nit',Wpb,Xb_tr)
        Xc_te=np.einsum('ij,njt->nit',Wpb,Xb_te)
        # Multi-classe: OVR
        n_cls = len(np.unique(y_tr))
        if n_cls == 2:
            W=_csp_bin(Xc_tr,y_tr,n=6)
            ftr.append(_logv(Xc_tr,W))
            fte.append(_logv(Xc_te,W))
        else:
            ft_r,ft_e=[],[]
            for c in range(n_cls):
                yb=(y_tr==c).astype(int)
                W=_csp_bin(Xc_tr,yb,n=6)
                ft_r.append(_logv(Xc_tr,W))
                ft_e.append(_logv(Xc_te,W))
            ftr.append(np.concatenate(ft_r,1))
            fte.append(np.concatenate(ft_e,1))
    return np.concatenate(ftr,1), np.concatenate(fte,1), True


def run_tsfbcsp(X_tr, y_tr, X_te, n_jobs):
    m = TSFBCSP(sfreq=250, n_jobs=n_jobs, n_subjects_train=n_subj - 1)
    return m.fit_transform(X_tr, y_tr), m.transform(X_te), True

ALL = {
    'csp':        run_csp,
    'acmcsp':     run_acmcsp,
    'rcsp':       run_rcsp,
    'mdm':        run_mdm,
    'fbcsp':      run_fbcsp,
    'fbacmcsp':   run_fbacmcsp,
    'fbrcspra':   run_fbrcspra,
    'fbcsp_pbea': run_fbcsp_pbea,
    'tsfbcsp':    run_tsfbcsp,
}

# Ordre par defaut: methodes cles GRI en premier, puis les autres
PRIORITY_ORDER = [
    'fbcsp_pbea',  # PBEA — cle pour validation GRI
    'tsfbcsp',     # TS   — cle pour validation GRI
    'fbcsp',       # reference filter-bank
    'csp',         # baseline
    'fbrcspra',    # filter-bank avance
    'fbacmcsp',    # filter-bank avance
    'mdm',         # Riemannien simple
    'rcsp',        # regularise
    'acmcsp',      # adaptatif
]

if args.methods == 'all':
    # Garder l ordre prioritaire: d abord les cles, puis les autres
    methods = [m for m in PRIORITY_ORDER if m in ALL] +               [m for m in ALL if m not in PRIORITY_ORDER]
else:
    methods = [m.strip() for m in args.methods.split(',')]

# ── Helper: format duration ───────────────────────────────────────
def _fmt(s):
    m, s = divmod(int(s), 60)
    return f"{m:02d}:{s:02d}"

# ── Load data ─────────────────────────────────────────────────────
with _silent():
    X_all, y_all, subject_ids = load_dataset(
        args.dataset, args.data_path, n_classes=args.n_classes,
        n_channels=args.n_channels if args.n_channels > 0 else None)

n_subj = len(X_all)
labels = ([f"A0{i+1}" for i in range(n_subj)] if args.dataset == 'bciciv2a'
          else [f"S{sid+1:03d}" for sid in subject_ids])

X_cat = np.concatenate(X_all)
y_cat = np.concatenate(y_all)
ids   = np.concatenate([np.full(len(y_all[i]), i) for i in range(n_subj)])

# ── Pre-compute train/test masks once (shared across methods) ──────
masks = [(ids != ts, ids == ts) for ts in range(n_subj)]

# ── Header ───────────────────────────────────────────────────────
SEP = "─" * 56

# ── Verbose: infos dataset + GRI ────────────────────────────
_N  = X_all[0].shape[0]   # trials/sujet
_C  = X_all[0].shape[1]   # canaux
_T  = X_all[0].shape[2]   # samples
_GRI = _N / (_C ** 2)
_zone = ('TS-FBCSP V2' if _GRI > 0.30
         else 'FBCSP-PBEA' if _GRI < 0.15
         else 'Zone limite')

print(f"\n{'='*56}")
print(f"  LOSO | {args.dataset.upper()} | {args.n_classes} classes | {n_subj} sujets")
print(f"  Shape: ({_N}, C={_C}, T={_T})")
print(f"  GRI = {_N}/{_C}^2 = {_GRI:.4f}  ->  {_zone}")
print(f"  Methods: {len(methods)}")
print(f"{'='*56}")

# ── Run each method ───────────────────────────────────────────────
all_results = {}

for mname in methods:
    OUT = os.path.join(results_dir, f"{mname}_loso_{_dataset_tag}.csv")

    # Resume: load already-done subjects
    done = {}
    if os.path.exists(OUT):
        with open(OUT, 'r') as f:
            for row in csv.DictReader(f):
                try: done[row['Subject']] = float(row['Accuracy'])
                except: pass

    print(f"\n  {SEP}")
    print(f"  {mname.upper():<12}  {'Sujet':<8} {'Accuracy':>9} {'Temps':>7} {'ETA':>9}")
    print(f"  {SEP}")

    f_out  = open(OUT, 'a', newline='')
    writer = csv.writer(f_out)
    if not done:
        writer.writerow(['Subject', 'Accuracy', 'Time_s'])

    accs  = list(done.values())
    times = []
    t_m   = time.time()

    for ts in range(n_subj):
        lbl = labels[ts]

        # Already computed — just print it
        if lbl in done:
            print(f"  {'':12}  {lbl:<8} {done[lbl]*100:>8.2f}%  {'skip':>6}")
            accs.append(done[lbl]) if done[lbl] not in accs else None
            continue

        t0 = time.time()
        tr_mask, te_mask = masks[ts]

        X_tr_full = X_cat[tr_mask]
        y_tr_full = y_cat[tr_mask]

        # Optional subsampling (PhysioNet)
        if args.max_train_per_subj > 0:
            max_total = args.max_train_per_subj * (n_subj - 1)
            if len(X_tr_full) > max_total:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(X_tr_full), max_total, replace=False)
                idx.sort()
                X_tr_full = X_tr_full[idx]
                y_tr_full = y_tr_full[idx]

        try:
            with _silent():
                out = ALL[mname](X_tr_full, y_tr_full, X_cat[te_mask], args.n_jobs)

            if len(out) == 4:
                _, _, _, y_pred = out
                acc = accuracy_score(y_cat[te_mask], y_pred)
            else:
                F_tr, F_te, _ = out
                sc   = StandardScaler()
                F_tr = sc.fit_transform(F_tr)
                F_te = sc.transform(F_te)
                with _silent():
                    clf = _svm()
                    clf.fit(F_tr, y_tr_full)
                acc = accuracy_score(y_cat[te_mask], clf.predict(F_te))

        except Exception as e:
            print(f"  {'':12}  {lbl:<8}  ERROR: {e}")
            acc = np.nan

        elapsed = time.time() - t0
        times.append(elapsed)
        accs.append(acc)

        # Write to CSV immediately
        writer.writerow([lbl, f'{acc:.6f}', f'{elapsed:.1f}'])
        f_out.flush()

        # ETA
        done_count = ts + 1
        remaining  = n_subj - done_count
        avg        = np.mean(times)
        eta_str    = _fmt(avg * remaining) if remaining > 0 else "--:--"

        print(f"  {'':12}  {lbl:<8} {acc*100:>8.2f}%  {_fmt(elapsed):>6}  ETA {eta_str}")

    f_out.close()

    mean_acc = np.nanmean(accs)
    std_acc  = np.nanstd(accs)
    all_results[mname] = mean_acc

    # Append summary stats to CSV
    with open(OUT, 'a', newline='') as f:
        w = csv.writer(f)
        w.writerow([])
        w.writerow(['Mean', f'{mean_acc:.6f}', ''])
        w.writerow(['Std',  f'{std_acc:.6f}',  ''])

    total_min = (time.time() - t_m) / 60
    print(f"  {SEP}")
    print(f"  {mname.upper():<12}  Mean: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%  "
          f"({total_min:.1f} min)")

# ── Final summary ─────────────────────────────────────────────────
print(f"\n{'='*56}")
print(f"  RÉSULTATS FINAUX — {args.dataset.upper()}")
print(f"  {'Méthode':<12}  {'Moyenne':>8}")
print(f"  {'─'*25}")
for m, acc in sorted(all_results.items(), key=lambda x: x[1]):
    print(f"  {m:<12}  {acc*100:>7.2f}%")
print(f"{'='*56}\n")
