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
from scipy.linalg import eigh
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

# ── Helpers CSP binaire (evite le bug OVR 2-classes) ─────────────
def _oas_cov(X, reg=1e-4):
    """OAS covariance. X:(N,C,T)->(N,C,C)."""
    N,C,T = X.shape
    S = np.einsum('nct,ndt->ncd',X,X)/T
    tr1 = np.trace(S,axis1=1,axis2=2)
    tr2 = np.einsum('nij,nji->n',S,S)
    mu = tr1/C
    rn = (1-2/C)*tr2+tr1**2
    rd = (T+1-2/C)*(tr2-tr1**2/C)
    rho = np.clip(np.where(rd>1e-12,rn/rd,reg),reg,1.)
    I = np.eye(C)[None]
    covs = (1-rho)[:,None,None]*S+(rho*mu)[:,None,None]*I
    return covs

def _csp_binary_fit(Xb, y, n_comp=6, reg=0.0):
    """CSP binaire (2 classes). Retourne filtres W:(C,n_comp)."""
    covs = _oas_cov(Xb)
    R0 = covs[y==0].mean(0); R1 = covs[y==1].mean(0)
    if reg > 0:   # regularisation Ledoit-Wolf simplifiee
        C = R0.shape[0]
        R0 = (1-reg)*R0 + reg*np.trace(R0)/C*np.eye(C)
        R1 = (1-reg)*R1 + reg*np.trace(R1)/C*np.eye(C)
    vals, vecs = eigh(R0, R0+R1)
    n2 = n_comp//2
    idx = list(range(n2)) + list(range(len(vals)-n2, len(vals)))
    return vecs[:,idx]  # (C, n_comp)

def _csp_binary_transform(Xb, W):
    """Appliquer filtres CSP et calculer logvar. -> (N, n_comp)."""
    Xf = np.einsum('ij,njt->nit', W.T, Xb)
    return np.log(np.maximum(np.var(Xf, axis=-1), 1e-12))

def _fit_rcsp(Xb, y):
    """RCSP binaire avec regularisation Ledoit-Wolf (rho=0.1)."""
    return _csp_binary_fit(Xb, y, n_comp=6, reg=0.1)

def run_rcsp(Xtr, ytr, Xte, n_jobs):
    Xtr_f, Xte_f = _bp(Xtr), _bp(Xte)
    W = _fit_rcsp(Xtr_f, ytr)
    Ftr = _csp_binary_transform(Xtr_f, W)
    Fte = _csp_binary_transform(Xte_f, W)
    return Ftr, Fte, True

def run_mdm(Xtr, ytr, Xte, n_jobs):
    m = RiemannMDMClassifier()
    m.fit(_bp(Xtr), ytr)
    return None, None, False, m.predict(_bp(Xte))

# Filtres par bande pour FBCSP/FBRCSPRA
_BANDS = [(8,12),(10,14),(12,16),(14,18),(16,20),(18,22),(20,24),(22,26),(24,30)]
def _make_sos(lo, hi, sfreq=250):
    nyq = 0.5*sfreq
    return butter(4,[max(lo/nyq,0.005),min(hi/nyq,0.995)],btype='band',output='sos')
_SOS_BANDS = [_make_sos(lo,hi) for lo,hi in _BANDS]

def _fb_features(X, W_list):
    """Extraire logvar CSP sur 9 bandes. -> (N, 9*n_comp)."""
    feats = []
    for b,(sos,W) in enumerate(zip(_SOS_BANDS, W_list)):
        Xb = sosfiltfilt(sos, X, axis=-1)
        feats.append(_csp_binary_transform(Xb, W))
    return np.concatenate(feats, axis=1)

def run_fbcsp(Xtr, ytr, Xte, n_jobs):
    W_list = []
    for sos in _SOS_BANDS:
        Xb = sosfiltfilt(sos, Xtr, axis=-1)
        W_list.append(_csp_binary_fit(Xb, ytr, n_comp=6, reg=0.0))
    return _fb_features(Xtr,W_list), _fb_features(Xte,W_list), True

def run_fbacmcsp(Xtr, ytr, Xte, n_jobs):
    m = FBACMCSPFeatureExtractor(sfreq=SFREQ, n_components=6)
    m.fit_population(Xtr)
    return m.fit_transform(Xtr, ytr), m.transform(Xte), True

def _riem_align(Xb, reg=1e-6):
    """Alignement Riemannien per-bande (RCSP-RA). Retourne X aligne."""
    covs = _oas_cov(Xb)
    M = covs.mean(0)
    M = (M+M.T)*.5
    vals,vecs = np.linalg.eigh(M)
    W = vecs@np.diag(np.maximum(vals,reg)**-0.5)@vecs.T
    return np.einsum('ij,njt->nit',W,Xb)

def run_fbrcspra(Xtr, ytr, Xte, n_jobs):
    W_list = []
    for sos in _SOS_BANDS:
        Xb_tr = sosfiltfilt(sos, Xtr, axis=-1)
        Xa_tr = _riem_align(Xb_tr)   # aligner train
        W_list.append(_csp_binary_fit(Xa_tr, ytr, n_comp=6, reg=0.05))
    # Test: aligner avec params train (approx: utiliser la meme matrice)
    feats_tr, feats_te = [], []
    for sos,W in zip(_SOS_BANDS, W_list):
        Xb_tr = sosfiltfilt(sos, Xtr, axis=-1)
        Xb_te = sosfiltfilt(sos, Xte, axis=-1)
        Xa_tr = _riem_align(Xb_tr)
        Xa_te = _riem_align(Xb_te)
        feats_tr.append(_csp_binary_transform(Xa_tr, W))
        feats_te.append(_csp_binary_transform(Xa_te, W))
    return np.concatenate(feats_tr,1), np.concatenate(feats_te,1), True

def run_tsfbcsp(Xtr, ytr, Xte, n_jobs):
    m = TSFBCSP(sfreq=SFREQ, n_jobs=n_jobs, n_subjects_train=n_subj-1)
    return m.fit_transform(Xtr, ytr), m.transform(Xte), True

def run_fbcsp_pbea(Xtr, ytr, Xte, n_jobs):
    """FBCSP-PBEA: Per-Band EA + CSP binaire (meilleur PhysioNet)."""
    feats_tr, feats_te = [], []
    for sos in _SOS_BANDS:
        # Filtrer
        Xb_tr = sosfiltfilt(sos, Xtr, axis=-1)
        Xb_te = sosfiltfilt(sos, Xte, axis=-1)
        # PBEA: W = (mean Sigma)^(-1/2) depuis train
        covs = _oas_cov(Xb_tr)
        A = covs.mean(0); A = (A+A.T)*.5
        vals, vecs = np.linalg.eigh(A)
        W_pb = vecs @ np.diag(np.maximum(vals,1e-6)**-0.5) @ vecs.T
        Xc_tr = np.einsum('ij,njt->nit', W_pb, Xb_tr)
        Xc_te = np.einsum('ij,njt->nit', W_pb, Xb_te)
        # CSP binaire sur signal blanchi
        W_csp = _csp_binary_fit(Xc_tr, ytr, n_comp=6)
        feats_tr.append(_csp_binary_transform(Xc_tr, W_csp))
        feats_te.append(_csp_binary_transform(Xc_te, W_csp))
    return np.concatenate(feats_tr,1), np.concatenate(feats_te,1), True


ALL_METHODS = {
    'csp':          run_csp,
    'acmcsp':       run_acmcsp,
    'rcsp':         run_rcsp,
    'mdm':          run_mdm,
    'fbcsp':        run_fbcsp,
    'fbacmcsp':     run_fbacmcsp,
    'fbrcspra':     run_fbrcspra,
    'fbcsp_pbea':   run_fbcsp_pbea,
    'tsfbcsp':      run_tsfbcsp,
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
