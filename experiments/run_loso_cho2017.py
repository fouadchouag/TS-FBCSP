"""
run_loso_cho2017.py
====================
Runner LOSO pour Cho2017 — validation theorie GRI.

Cho2017: 52 sujets | 64 canaux | GRI=0.049
PREDICTION: FBCSP-PBEA doit gagner (GRI < 0.15)

Usage:
    python run_loso_cho2017.py
    python run_loso_cho2017.py --data_path data/cho2017
    python run_loso_cho2017.py --methods fbcsp_pbea,tsfbcsp,fbcsp,csp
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

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.tsfbcsp   import TSFBCSP
from features.csp       import CSPFeatureExtractor
from features.acmcsp    import ACMCSPFeatureExtractor
from features.fbacmcsp  import FBACMCSP as FBACMCSPFeatureExtractor
from features.riemann   import RiemannMDMClassifier

# loader_cho2017.py doit etre dans data/ (meme que loader_bnci2014002)
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_root, 'data'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader_cho2017 import load_cho2017

import contextlib
@contextlib.contextmanager
def _silent():
    _o,_e=sys.stdout,sys.stderr
    sys.stdout=io.StringIO(); sys.stderr=io.StringIO()
    try: yield
    finally: sys.stdout=_o; sys.stderr=_e

parser = argparse.ArgumentParser()
parser.add_argument('--data_path', default='data/cho2017')
parser.add_argument('--n_jobs',    default=-1, type=int)
parser.add_argument('--methods',   default='all')
args = parser.parse_args()

N_CLASSES = 2
SFREQ     = 250

results_dir = os.path.join('results','cho2017','loso')
os.makedirs(results_dir, exist_ok=True)

_sos_bp = butter(4,[8/125,30/125],btype='band',output='sos')
def _bp(X, chunk=200):
    # Filtrer par chunks pour eviter OOM (52 sujets x 200 trials = gros)
    out = np.empty_like(X)
    for i in range(0, len(X), chunk):
        sl = X[i:i+chunk].astype(np.float32)
        out[i:i+chunk] = sosfiltfilt(_sos_bp, sl, axis=-1)
    return out
def _svm(): return SVC(kernel='rbf',C=4,gamma='scale',random_state=42)

# ── Helpers CSP binaire ───────────────────────────────────────────
def _oas_cov(X, reg=1e-4):
    N,C,T=X.shape
    S=np.einsum('nct,ndt->ncd',X,X)/T
    tr1=np.trace(S,axis1=1,axis2=2)
    tr2=np.einsum('nij,nji->n',S,S)
    mu=tr1/C
    rn=(1-2/C)*tr2+tr1**2; rd=(T+1-2/C)*(tr2-tr1**2/C)
    rho=np.clip(np.where(rd>1e-12,rn/rd,reg),reg,1.)
    I=np.eye(C)[None]
    return (1-rho)[:,None,None]*S+(rho*mu)[:,None,None]*I

def _csp_bin(Xb, y, n_comp=6, reg=0.0):
    covs=_oas_cov(Xb)
    R0,R1=covs[y==0].mean(0),covs[y==1].mean(0)
    if reg>0:
        C=R0.shape[0]
        R0=(1-reg)*R0+reg*np.trace(R0)/C*np.eye(C)
        R1=(1-reg)*R1+reg*np.trace(R1)/C*np.eye(C)
    vals,vecs=eigh(R0,R0+R1)
    n2=n_comp//2
    idx=list(range(n2))+list(range(len(vals)-n2,len(vals)))
    return vecs[:,idx]

def _logvar(Xb, W):
    Xf=np.einsum('ij,njt->nit',W.T,Xb)
    return np.log(np.maximum(np.var(Xf,axis=-1),1e-12))

BANDS=[(8,12),(10,14),(12,16),(14,18),(16,20),(18,22),(20,24),(22,26),(24,30)]
_SOS_BANDS=[butter(4,[max(lo/125,0.005),min(hi/125,0.995)],btype='band',output='sos')
            for lo,hi in BANDS]

# ── Runners ───────────────────────────────────────────────────────
def run_csp(Xtr,ytr,Xte,nj):
    m=CSPFeatureExtractor(n_components=6)
    return m.fit_transform(_bp(Xtr),ytr),m.transform(_bp(Xte)),True

def run_acmcsp(Xtr,ytr,Xte,nj):
    m=ACMCSPFeatureExtractor(n_components=6)
    m.fit_population(_bp(Xtr))
    return m.fit_transform(_bp(Xtr),ytr),m.transform(_bp(Xte)),True

def run_rcsp(Xtr,ytr,Xte,nj):
    Xb,Xbt=_bp(Xtr),_bp(Xte)
    W=_csp_bin(Xb,ytr,n_comp=6,reg=0.1)
    return _logvar(Xb,W),_logvar(Xbt,W),True

def run_mdm(Xtr,ytr,Xte,nj):
    m=RiemannMDMClassifier(); m.fit(_bp(Xtr),ytr)
    return None,None,False,m.predict(_bp(Xte))

def _bp_band(X, sos, chunk=200):
    out = np.empty_like(X)
    for i in range(0, len(X), chunk):
        sl = X[i:i+chunk].astype(np.float32)
        out[i:i+chunk] = sosfiltfilt(sos, sl, axis=-1)
    return out

def run_fbcsp(Xtr,ytr,Xte,nj):
    Wl=[]; ftr,fte=[],[]
    for sos in _SOS_BANDS:
        Xb=_bp_band(Xtr,sos)
        W=_csp_bin(Xb,ytr,n_comp=6); Wl.append(W)
        ftr.append(_logvar(Xb,W))
        fte.append(_logvar(_bp_band(Xte,sos),W))
    return np.concatenate(ftr,1),np.concatenate(fte,1),True

def run_fbacmcsp(Xtr,ytr,Xte,nj):
    m=FBACMCSPFeatureExtractor(sfreq=SFREQ,n_components=6)
    m.fit_population(Xtr)
    return m.fit_transform(Xtr,ytr),m.transform(Xte),True

def run_fbrcspra(Xtr,ytr,Xte,nj):
    ftr,fte=[],[]
    for sos in _SOS_BANDS:
        def align(X):
            Xb=_bp_band(X,sos)
            covs=_oas_cov(Xb); M=covs.mean(0); M=(M+M.T)*.5
            vals,vecs=np.linalg.eigh(M)
            W=vecs@np.diag(np.maximum(vals,1e-6)**-0.5)@vecs.T
            return np.einsum('ij,njt->nit',W,Xb)
        Xa=align(Xtr); W=_csp_bin(Xa,ytr,n_comp=6,reg=0.05)
        ftr.append(_logvar(Xa,W)); fte.append(_logvar(align(Xte),W))
    return np.concatenate(ftr,1),np.concatenate(fte,1),True

def run_fbcsp_pbea(Xtr,ytr,Xte,nj):
    """FBCSP-PBEA: meilleur sur PhysioNet (GRI=0.093). Predit gagnant ici."""
    ftr,fte=[],[]
    for sos in _SOS_BANDS:
        Xb_tr=_bp_band(Xtr,sos)
        Xb_te=_bp_band(Xte,sos)
        covs=_oas_cov(Xb_tr); A=covs.mean(0); A=(A+A.T)*.5
        vals,vecs=np.linalg.eigh(A)
        W_pb=vecs@np.diag(np.maximum(vals,1e-6)**-0.5)@vecs.T
        Xc_tr=np.einsum('ij,njt->nit',W_pb,Xb_tr)
        Xc_te=np.einsum('ij,njt->nit',W_pb,Xb_te)
        W=_csp_bin(Xc_tr,ytr,n_comp=6)
        ftr.append(_logvar(Xc_tr,W)); fte.append(_logvar(Xc_te,W))
    return np.concatenate(ftr,1),np.concatenate(fte,1),True

def run_tsfbcsp(Xtr,ytr,Xte,nj):
    m=TSFBCSP(sfreq=SFREQ,n_jobs=nj,n_subjects_train=n_subj-1)
    return m.fit_transform(Xtr,ytr),m.transform(Xte),True

ALL_METHODS={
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
methods=(list(ALL_METHODS.keys()) if args.methods=='all'
         else [m.strip() for m in args.methods.split(',')])

def _fmt(s):
    m,s=divmod(int(s),60); return f"{m:02d}:{s:02d}"

# ── Chargement ────────────────────────────────────────────────────
print(f"\n{'='*54}")
print(f"  CHO2017  |  GRI=0.049  |  PREDICTION: FBCSP-PBEA")
print(f"  data_path: {args.data_path}")
print(f"{'='*54}")

# Diagnostic: lister les fichiers disponibles
import glob
mat_files = glob.glob(os.path.join(args.data_path, '*.mat'))
print(f"  Fichiers .mat trouves: {len(mat_files)}")
if mat_files:
    names = sorted([os.path.basename(f) for f in mat_files])
    print(f"  Premiers: {names[:5]}")
    print(f"  Derniers: {names[-3:]}")
else:
    print(f"  AUCUN fichier .mat dans {os.path.abspath(args.data_path)}")
    print(f"  Verifiez que les fichiers sont bien dans ce dossier.")
    sys.exit(1)

with _silent():
    X_all,y_all,subject_ids=load_cho2017(
        args.data_path,sfreq_target=SFREQ,verbose=False)

n_subj=len(X_all)
labels=[f"S{i+1:02d}" for i in range(n_subj)]
X_cat=np.concatenate(X_all); y_cat=np.concatenate(y_all)
ids=np.concatenate([np.full(len(y_all[i]),i) for i in range(n_subj)])
masks=[(ids!=ts,ids==ts) for ts in range(n_subj)]

print(f"  {n_subj} sujets | shape:{X_all[0].shape} | "
      f"LH={sum(y_cat==0)} RH={sum(y_cat==1)}")

# ── LOSO ──────────────────────────────────────────────────────────
SEP="─"*54
all_results={}

for mname in methods:
    if mname not in ALL_METHODS:
        print(f"  Inconnu: {mname}"); continue

    OUT=os.path.join(results_dir,f"{mname}_loso_cho2017.csv")
    done={}
    if os.path.exists(OUT):
        with open(OUT) as f:
            for row in csv.DictReader(f):
                try: done[row['Subject']]=float(row['Accuracy'])
                except: pass

    print(f"\n  {SEP}")
    print(f"  {mname.upper():<14} {'Sujet':<6} {'Acc':>8} {'T':>7} {'ETA':>9}")
    print(f"  {SEP}")

    fout=open(OUT,'a',newline=''); writer=csv.writer(fout)
    if not done: writer.writerow(['Subject','Accuracy','Time_s'])

    accs,times=list(done.values()),[]
    t0_method=time.time()

    for ts in range(n_subj):
        lbl=labels[ts]
        if lbl in done:
            print(f"  {'':14}  {lbl:<6} {done[lbl]*100:>7.2f}%  {'skip':>7}")
            if done[lbl] not in accs: accs.append(done[lbl])
            continue

        t0=time.time()
        tr_m,te_m=masks[ts]
        Xtr,ytr=X_cat[tr_m],y_cat[tr_m]
        Xte,yte=X_cat[te_m],y_cat[te_m]

        try:
            with _silent():
                out=ALL_METHODS[mname](Xtr,ytr,Xte,args.n_jobs)
            if len(out)==4:
                acc=accuracy_score(yte,out[3])
            else:
                Ftr,Fte,_=out
                sc=StandardScaler()
                with _silent():
                    clf=_svm(); clf.fit(sc.fit_transform(Ftr),ytr)
                acc=accuracy_score(yte,clf.predict(sc.transform(Fte)))
        except Exception as e:
            print(f"  {'':14}  {lbl:<6}  ERR: {e}"); acc=np.nan

        el=time.time()-t0; times.append(el); accs.append(acc)
        writer.writerow([lbl,f'{acc:.6f}',f'{el:.1f}']); fout.flush()
        rem=n_subj-(ts+1)
        eta=_fmt(np.mean(times)*rem) if rem>0 else "--:--"
        print(f"  {'':14}  {lbl:<6} {acc*100:>7.2f}%  {_fmt(el):>7}  ETA {eta}")

    fout.close()
    mu,sg=np.nanmean(accs),np.nanstd(accs)
    all_results[mname]=mu
    with open(OUT,'a',newline='') as f:
        w=csv.writer(f)
        w.writerow([]); w.writerow(['Mean',f'{mu:.6f}',''])
        w.writerow(['Std',f'{sg:.6f}',''])
    print(f"  {SEP}")
    print(f"  {mname.upper():<14}  Mean={mu*100:.2f}% ± {sg*100:.2f}%  "
          f"({(time.time()-t0_method)/60:.1f} min)")

# ── Final ─────────────────────────────────────────────────────────
print(f"\n{'='*54}")
print(f"  RESULTATS FINAUX — CHO2017")
print(f"  Chance:{100/N_CLASSES:.1f}%  |  GRI=0.049  |  {n_subj} sujets")
print(f"  {'Methode':<16} {'Accuracy':>10}")
print(f"  {'─'*30}")
for m,v in sorted(all_results.items(),key=lambda x:x[1],reverse=True):
    print(f"  {m:<16} {v*100:>9.2f}%")

print()
print(f"  PREDICTION: FBCSP-PBEA > TS-FBCSP  (GRI=0.049 < 0.15)")
if 'fbcsp_pbea' in all_results and 'tsfbcsp' in all_results:
    ok=all_results['fbcsp_pbea']>all_results['tsfbcsp']
    d=(all_results['fbcsp_pbea']-all_results['tsfbcsp'])*100
    s=f"CONFIRMEE ✓ (+{d:.2f}pp)" if ok else f"INFIRMEE ✗ ({d:.2f}pp)"
    print(f"  PBEA vs TS: {all_results['fbcsp_pbea']*100:.2f}% vs "
          f"{all_results['tsfbcsp']*100:.2f}%  →  {s}")
print(f"{'='*54}\n")
