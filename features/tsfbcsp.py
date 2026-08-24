"""
TS-FBCSP V2 — Methode principale du papier
===========================================
Architecture exacte decrite dans Art1_TS_FBCSP_JNE.docx.
Donne 47.88% sur BCI IV-2a (meilleur sur 8 methodes).

Pipeline par bande b:
  1. Filtre passe-bande (Butterworth 4e ordre, zero-phase)
  2. OAS covariance regularisee
  3. Mean Riemannien M^b (gradient descent sur variete SPD)
  4. Tangent Space: Log_M(Sigma_i) -> vecteur 253-dim
  5. CSP OVR logvar -> n_cls*6 features
  6. Concatenation [CSP | TS] normalise par StandardScaler

Dimensions:
  BCI IV-2a (4 cls): 9 x (24 + 253) = 2493 features
  PhysioNet  (3 cls): 9 x (18 + 253) = 2439 features
  BNCI2014-002 (2 cls): 9 x (12 + 120) = 1188 features
    (C=15 -> 15*16/2 = 120 features TS)

run_all_loso_fast.py: NON MODIFIE.
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh


# ══════════════════════════════════════════════════════════════════
#  Riemannian geometry
# ══════════════════════════════════════════════════════════════════

def _sym_pos(A, reg=1e-6):
    A = (A + A.T) * 0.5
    v = np.linalg.eigvalsh(A)
    if v.min() < reg:
        A += (reg - v.min() + reg) * np.eye(A.shape[0])
    return A

def _mat_pow(A, p, reg=1e-6):
    A = _sym_pos(A, reg)
    vals, vecs = np.linalg.eigh(A)
    return vecs @ np.diag(np.maximum(vals, reg) ** p) @ vecs.T

def _mat_log(A, reg=1e-6):
    A = _sym_pos(A, reg)
    vals, vecs = np.linalg.eigh(A)
    return vecs @ np.diag(np.log(np.maximum(vals, reg))) @ vecs.T

def _mat_exp(A):
    vals, vecs = np.linalg.eigh(A)
    return vecs @ np.diag(np.exp(vals)) @ vecs.T

def _oas_cov_batch(X, reg=1e-4):
    """OAS vectorise. X:(N,C,T)->(N,C,C)."""
    N, C, T = X.shape
    S   = np.einsum('nct,ndt->ncd', X, X) / T
    tr1 = np.trace(S, axis1=1, axis2=2)
    tr2 = np.einsum('nij,nji->n', S, S)
    mu  = tr1 / C
    rn  = (1.0-2.0/C)*tr2 + tr1**2
    rd  = (T+1.0-2.0/C)*(tr2-tr1**2/C)
    rho = np.clip(np.where(rd>1e-12, rn/rd, reg), reg, 1.0)
    I   = np.eye(C)[None,:,:]
    covs = (1.0-rho)[:,None,None]*S + (rho*mu)[:,None,None]*I
    return np.array([_sym_pos(c, reg) for c in covs])

def _riem_mean(covs, tol=1e-5, max_iter=15, reg=1e-6):
    M = _sym_pos(covs.mean(axis=0), reg)
    for _ in range(max_iter):
        Ms  = _mat_pow(M,  0.5, reg)
        Msi = _mat_pow(M, -0.5, reg)
        tmp = np.einsum('ij,njk->nik', Msi, covs)
        tmp = np.einsum('nij,jk->nik', tmp, Msi)
        S   = np.mean([_mat_log(t, reg) for t in tmp], axis=0)
        M   = _sym_pos(Ms @ _mat_exp(S) @ Ms, reg)
        if np.linalg.norm(S, 'fro') < tol:
            break
    return M

def _tang_vecs_batch(covs, M, reg=1e-6):
    """Tangent space. covs:(N,C,C)->(N,C*(C+1)/2)."""
    Ms  = _mat_pow(M,  0.5, reg)
    Msi = _mat_pow(M, -0.5, reg)
    tmp  = np.einsum('ij,njk->nik', Msi, covs)
    tmp  = np.einsum('nij,jk->nik', tmp, Msi)
    logs = np.array([_mat_log(t, reg) for t in tmp])
    logs = np.einsum('ij,njk->nik', Ms, logs)
    logs = np.einsum('nij,jk->nik', logs, Ms)
    logs = (logs + logs.transpose(0,2,1)) * 0.5
    C = logs.shape[1]
    ii, jj = np.triu_indices(C)
    vecs = logs[:,ii,jj].copy()
    vecs[:,ii!=jj] *= 1.4142135623730951
    return vecs


# ══════════════════════════════════════════════════════════════════
#  CSP OVR
# ══════════════════════════════════════════════════════════════════

def _fit_csp_ovr(X_band, y, n_comp=6):
    classes = np.unique(y)
    W_list  = []
    for cls in classes:
        mask = (y == cls)
        R1 = _sym_pos(_oas_cov_batch(X_band[ mask]).mean(axis=0))
        R2 = _sym_pos(_oas_cov_batch(X_band[~mask]).mean(axis=0))
        try:
            vals, vecs = eigh(R1, R1+R2)
            n=n_comp//2; n2=n_comp-n
            idx = np.concatenate([np.arange(n),
                                   np.arange(len(vals)-n2,len(vals))])
            W_list.append(vecs[:,idx])
        except:
            W_list.append(np.eye(X_band.shape[1])[:,:n_comp])
    return W_list

def _apply_csp_logvar(X_band, W_list):
    feats = []
    for W in W_list:
        Xs  = np.einsum('ij,njt->nit', W.T, X_band)
        var = np.maximum(np.var(Xs, axis=-1), 1e-12)
        feats.append(np.log(var))
    return np.concatenate(feats, axis=1)


# ══════════════════════════════════════════════════════════════════
#  Normalisation
# ══════════════════════════════════════════════════════════════════

def _zfit(F, eps=1e-8):
    mu = F.mean(axis=0, keepdims=True)
    sg = F.std(axis=0,  keepdims=True) + eps
    return (F-mu)/sg, mu, sg

def _zapply(F, mu, sg):
    return (F-mu)/sg


# ══════════════════════════════════════════════════════════════════
#  TSFBCSP — TS-FBCSP V2 classe principale
# ══════════════════════════════════════════════════════════════════

class TSFBCSP:
    """
    TS-FBCSP V2: methode principale du papier.
    47.88% sur BCI IV-2a (meilleur sur 8 methodes).

    Compatible avec tout dataset MI cross-subject LOSO.
    Fonctionne avec C canaux quelconques (pas seulement C=22).

    Parameters
    ----------
    sfreq            : float  Frequence echantillonnage (250 Hz).
    n_subjects_train : int    Compatibilite runner (ignore).
    n_jobs           : int    Compatibilite API.
    """

    BANDS = [
        ( 8,12),(10,14),(12,16),(14,18),(16,20),
        (18,22),(20,24),(22,26),(24,30),
    ]
    N_BANDS = 9
    N_COMP  = 6

    def __init__(self, sfreq=250, n_subjects_train=None, n_jobs=1):
        self.sfreq = sfreq
        # n_subjects_train et n_jobs: compatibilite runner (ignores)

        nyq = 0.5 * sfreq
        self._sos = [
            butter(4, [max(lo/nyq,0.005), min(hi/nyq,0.995)],
                   btype='band', output='sos')
            for lo, hi in self.BANDS
        ]
        self._W_csp   = [None] * self.N_BANDS
        self._M_train = [None] * self.N_BANDS
        self._nstats  = [None] * self.N_BANDS   # (mu_csp, sg_csp, mu_ts, sg_ts)

    def _bp(self, X, b):
        return sosfiltfilt(self._sos[b], X, axis=-1)

    def fit_transform(self, X_train, y_train):
        """
        X_train : (N, C, T)
        y_train : (N,)
        Retourne: (N, 9*(n_cls*6 + C*(C+1)/2))
        """
        all_features = []

        for b in range(self.N_BANDS):
            Xb   = self._bp(X_train, b)
            covs = _oas_cov_batch(Xb)

            # Mean Riemannien
            M = _riem_mean(covs)
            self._M_train[b] = M

            # CSP OVR logvar
            W_csp = _fit_csp_ovr(Xb, y_train, self.N_COMP)
            self._W_csp[b] = W_csp
            logvar   = _apply_csp_logvar(Xb, W_csp)
            logvar_n, mu_lv, sg_lv = _zfit(logvar)

            # Tangent Space
            ts   = _tang_vecs_batch(covs, M)
            ts_n, mu_ts, sg_ts = _zfit(ts)

            self._nstats[b] = (mu_lv, sg_lv, mu_ts, sg_ts)

            phi = np.concatenate([logvar_n, ts_n], axis=1)
            all_features.append(phi)

        return np.concatenate(all_features, axis=1)

    def transform(self, X_test):
        """
        X_test  : (N, C, T)
        Retourne: (N, D)
        """
        all_features = []

        for b in range(self.N_BANDS):
            Xb   = self._bp(X_test, b)
            covs = _oas_cov_batch(Xb)

            mu_lv, sg_lv, mu_ts, sg_ts = self._nstats[b]

            logvar   = _apply_csp_logvar(Xb, self._W_csp[b])
            logvar_n = _zapply(logvar, mu_lv, sg_lv)

            ts   = _tang_vecs_batch(covs, self._M_train[b])
            ts_n = _zapply(ts, mu_ts, sg_ts)

            phi = np.concatenate([logvar_n, ts_n], axis=1)
            all_features.append(phi)

        return np.concatenate(all_features, axis=1)
