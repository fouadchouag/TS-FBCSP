"""
loader_bnci2014002.py — Loader BNCI2014-002 sans MOABB
=======================================================
Lit les fichiers S01T.mat ... S14E.mat telecharges depuis
https://bnci-horizon-2020.eu/database/data-sets/002-2014/

Structure .mat:
  data.X     -> (T_total x C)  signal EEG brut
  data.trial -> indices debut essais (1-indexed MATLAB)
  data.y     -> labels: 1=RH (Right Hand), 2=Feet
  data.fs    -> 512 Hz

Sessions:
  T = 5 runs x 20 trials = 100 trials/sujet
  E = 3 runs x 20 trials =  60 trials/sujet
  T+E combined = 160 trials/sujet

GRI = 160/225 = 0.711  -> TS-FBCSP V2 predit
"""

import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy.io import loadmat
from scipy.signal import resample as sp_resample

SFREQ_ORIG = 512.0
T_MI_START = 3.0   # secondes: debut imagerie motrice dans le trial
T_MI_END   = 5.0   # secondes: fin imagerie motrice (2s de MI)


def _load_one_mat(fpath, t_start=T_MI_START, t_end=T_MI_END):
    """Charger un fichier .mat et extraire les epochs (N, C, T)."""
    mat  = loadmat(fpath, squeeze_me=True, struct_as_record=False)
    data = mat['data']

    # Gerer struct unique ou array de structs (plusieurs runs)
    runs = data if hasattr(data, '__len__') and not hasattr(data, 'X') \
                else [data]

    i_start = int(t_start * SFREQ_ORIG)
    i_end   = int(t_end   * SFREQ_ORIG)
    T_epoch = i_end - i_start

    X_list, y_list = [], []

    for run in runs:
        try:
            eeg = np.array(run.X, dtype=np.float64)   # (T_total, C)
            if eeg.ndim != 2: continue

            # Corriger l orientation si necessaire
            if eeg.shape[0] < eeg.shape[1] and eeg.shape[0] <= 20:
                eeg = eeg.T

            trial_pos = np.array(run.trial, dtype=int).flatten()
            if trial_pos.min() > 0:
                trial_pos -= 1   # MATLAB 1-indexed -> Python 0-indexed

            labels = np.array(run.y, dtype=int).flatten()

            for pos, label in zip(trial_pos, labels):
                s, e = pos + i_start, pos + i_end
                if e > eeg.shape[0]: continue
                X_list.append(eeg[s:e, :].T.astype(np.float32))  # (C, T)
                y_list.append(int(label) - 1)  # 1->0 (RH), 2->1 (Feet)

        except AttributeError:
            continue

    if not X_list:
        raise ValueError(f"Aucun essai extrait depuis {os.path.basename(fpath)}")

    return np.array(X_list), np.array(y_list, dtype=int)


def _resample(X, sfreq_target):
    """X: (N,C,T) -> (N,C,T_new)"""
    N, C, T = X.shape
    T_new = int(round(T * sfreq_target / SFREQ_ORIG))
    out = np.zeros((N, C, T_new), dtype=np.float32)
    for n in range(N):
        for c in range(C):
            out[n, c] = sp_resample(X[n, c], T_new).astype(np.float32)
    return out


def _apply_ea(X_all):
    """Euclidean Alignment identique au runner principal."""
    def sym_pos(A, r=1e-6):
        A = (A+A.T)*.5; v=np.linalg.eigvalsh(A)
        if v.min()<r: A+=(r-v.min()+r)*np.eye(len(A))
        return A
    def mat_pow(A, p, r=1e-6):
        A=sym_pos(A,r); vals,vecs=np.linalg.eigh(A)
        return vecs@np.diag(np.maximum(vals,r)**p)@vecs.T

    result = []
    for X_s in X_all:
        N,C,T = X_s.shape
        S = np.einsum('nct,ndt->ncd',X_s,X_s)/T
        tr = np.trace(S,axis1=1,axis2=2)[:,None,None]
        A  = sym_pos((S/np.maximum(tr,1e-10)).mean(0))
        W  = mat_pow(A,-0.5)
        result.append(np.einsum('ij,njt->nit',W,X_s))
    return result


def load_bnci2014002(data_path, sfreq_target=250,
                     use_sessions='both', verbose=True):
    """
    Charger BNCI2014-002 depuis les fichiers .mat.

    Parameters
    ----------
    data_path    : str   Dossier contenant S01T.mat...S14E.mat
    sfreq_target : int   Frequence cible apres resample (defaut: 250 Hz)
    use_sessions : str   'T', 'E', ou 'both' (defaut)
    verbose      : bool

    Returns
    -------
    X_all       : list de 14 arrays (N_trials, C=15, T)  [EA applique]
    y_all       : list de 14 arrays (N_trials,)  [0=RH, 1=Feet]
    subject_ids : list [0..13]
    """
    if verbose:
        print(f"Chargement BNCI2014-002 | sessions={use_sessions} | "
              f"sfreq={sfreq_target}Hz")

    X_all, y_all, subject_ids = [], [], []

    for subj in range(1, 15):
        Xs, ys = [], []
        for sess in (['T','E'] if use_sessions=='both'
                     else [use_sessions.upper()]):
            fpath = os.path.join(data_path, f"S{subj:02d}{sess}.mat")
            if not os.path.exists(fpath):
                if verbose:
                    print(f"  S{subj:02d}{sess}: manquant")
                continue
            try:
                X_s, y_s = _load_one_mat(fpath)
                Xs.append(X_s); ys.append(y_s)
            except Exception as e:
                if verbose:
                    print(f"  S{subj:02d}{sess}: ERREUR — {e}")

        if not Xs: continue

        X_tot = np.concatenate(Xs, axis=0)
        y_tot = np.concatenate(ys, axis=0)

        # Resample 512 -> 250 Hz
        if abs(SFREQ_ORIG - sfreq_target) > 1:
            X_tot = _resample(X_tot, sfreq_target)

        # Convertir V -> µV si necessaire
        if np.abs(X_tot).mean() < 1e-3:
            X_tot *= 1e6

        X_all.append(X_tot); y_all.append(y_tot)
        subject_ids.append(subj - 1)

        if verbose:
            print(f"  S{subj:02d}: {X_tot.shape}  "
                  f"RH={sum(y_tot==0)}  Feet={sum(y_tot==1)}")

    if not X_all:
        raise FileNotFoundError(
            f"Aucun fichier dans {data_path}\n"
            "Lancez: python download_bnci2014002.py --output " + data_path
        )

    # EA global
    X_all = _apply_ea(X_all)

    if verbose:
        N, C = X_all[0].shape[0], X_all[0].shape[1]
        gri  = N / C**2
        zone = 'TS-FBCSP V2' if gri > 0.30 else (
               'FBCSP-PBEA' if gri < 0.15 else 'Zone limite')
        print(f"\n  Total: {len(X_all)} sujets | "
              f"GRI={N}/{C}²={gri:.3f} → {zone}")

    return X_all, y_all, subject_ids
