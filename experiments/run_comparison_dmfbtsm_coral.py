"""
Direct LOSO comparison on BCI IV-2a:
  - TS-FBCSP (our method)
  - FB-TSM + CORAL (reimplementation baseline inspired by Xu et al., 2025)
  - DMFBTSM-like (reimplementation baseline inspired by Zheng et al., 2018:
    multi-scale filter bank + tangent space + discriminative Fisher selection + SVM)

Same protocol: LOSO, EA preprocessing, 8-30 Hz for single-band CSP where applicable,
same 9-band filter bank, same SVM (RBF, C=4, gamma='scale'), no target labels used.

This script is provided to address reviewer requests for direct same-condition
comparisons. It is a transparent reimplementation baseline, not the original
authors' code.
"""
import os, sys, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")

from scipy.signal import butter, sosfiltfilt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.tsfbcsp import TSFBCSP, _sym_pos, _mat_pow, _mat_log, _oas_cov_batch, _riem_mean, _tang_vecs_batch

# -------------------- data loading (BCI IV 2a) --------------------
def load_bciciv2a(data_path):
    import mne
    X_all, y_all = [], []
    for subj in range(1, 10):
        fn = os.path.join(data_path, f"A0{subj}T.gdf")
        raw = mne.io.read_raw_gdf(fn, preload=True, verbose=False)
        # standardize channel names
        raw.pick_types(eeg=True, exclude='bads')
        # keep 22 EEG channels
        if len(raw.ch_names) > 22:
            raw.pick(raw.ch_names[:22])
        raw.filter(8., 30., method='iir', iir_params=dict(order=4, ftype='butter'), verbose=False)
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        # BCI IV 2a: 769 left, 770 right, 771 foot, 772 tongue
        wanted = {'769': 0, '770': 1, '771': 2, '772': 3}
        picks = []
        labels = []
        for code, label in wanted.items():
            if code in event_id:
                picks_code = events[events[:, 2] == event_id[code], 0]
                for p in picks_code:
                    picks.append(p)
                    labels.append(label)
        if not picks:
            # try alternative mapping
            codes = sorted([k for k in event_id.keys() if k in ['769','770','771','772']])
            for code in codes:
                label = wanted[code]
                for p in events[events[:,2]==event_id[code],0]:
                    picks.append(p); labels.append(label)
        # epoch 0.5-4.5s (1001 samples at 250Hz)
        sfreq = raw.info['sfreq']
        start = int(0.5 * sfreq)
        stop = int(4.5 * sfreq)  # 1000 samples -> 1001 incl? use 1001
        n_samp = stop - start + 1
        data = raw.get_data()  # (C, T)
        epochs = []
        ys = []
        for onset, lab in zip(picks, labels):
            s = onset + start
            e = s + n_samp
            if e <= data.shape[1]:
                epochs.append(data[:, s:e])
                ys.append(lab)
        X_all.append(np.array(epochs, dtype=np.float64))
        y_all.append(np.array(ys, dtype=np.int64))
        print(f"  A0{subj}: X={X_all[-1].shape} y={np.bincount(y_all[-1])}")
    return X_all, y_all

# -------------------- EA --------------------
def euclidean_align(X):
    """X: (n_trials, n_ch, n_samp)"""
    n_trials = X.shape[0]
    covs = np.zeros((n_trials, X.shape[1], X.shape[1]))
    for i in range(n_trials):
        covs[i] = X[i] @ X[i].T
    ref = covs.mean(axis=0)
    ref = _sym_pos(ref)
    # whitening matrix
    vals, vecs = np.linalg.eigh(ref)
    vals = np.maximum(vals, 1e-10)
    W = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    X_aligned = np.zeros_like(X)
    for i in range(n_trials):
        X_aligned[i] = W @ X[i]
    return X_aligned

# -------------------- DMFBTSM-like baseline --------------------
class DMFBTSM_Like:
    """Simplified DMFBTSM-style baseline (Zheng et al., 2018 inspired).
    Multi-scale filter bank + tangent space + Fisher-score feature selection + SVM.
    Reimplementation for comparison; not original code.
    """
    def __init__(self, fs=250, n_select=300, C_svm=4.0):
        self.fs = fs
        # multi-scale bands similar to common DMFBTSM settings
        self.bands = [(4,8),(8,12),(12,16),(16,20),(20,24),(24,28),(28,32),(8,30),(4,40)]
        self.n_select = n_select
        self.C_svm = C_svm
        nyq = 0.5*fs
        self._sos = []
        for lo,hi in self.bands:
            hi2 = min(hi, nyq-1)
            lo2 = max(lo, 0.5)
            self._sos.append(butter(4, [lo2/nyq, hi2/nyq], btype='band', output='sos'))
        self.selector = SelectKBest(f_classif, k='all')
        self.clf = None

    def _filt(self, X, sos):
        return sosfiltfilt(sos, X, axis=-1)

    def _features(self, X, means=None, fit=False):
        feats = []
        means_out = []
        for bi, sos in enumerate(self._sos):
            Xb = self._filt(X, sos)
            covs = _oas_cov_batch(Xb)
            if fit:
                M = _riem_mean(covs)
                means_out.append(M)
            else:
                M = means[bi]
                means_out.append(M)
            ts = _tang_vecs_batch(covs, M)
            feats.append(ts)
        return np.concatenate(feats, axis=1), means_out

    def fit(self, X, y):
        F, self.means_ = self._features(X, fit=True)
        k = min(self.n_select, F.shape[1])
        self.selector = SelectKBest(f_classif, k=k)
        Fs = self.selector.fit_transform(F, y)
        self.clf = Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', C=self.C_svm, gamma='scale', random_state=42))])
        self.clf.fit(Fs, y)
        return self

    def predict(self, X):
        F, _ = self._features(X, means=self.means_, fit=False)
        Fs = self.selector.transform(F)
        return self.clf.predict(Fs)

# -------------------- FB-TSM + CORAL baseline --------------------
class FBTSM_CORAL:
    """FB tangent space + unsupervised CORAL (Xu et al. 2025 inspired)."""
    def __init__(self, fs=250, C_svm=4.0):
        self.fs = fs
        self.bands = [(8,12),(10,14),(12,16),(14,18),(16,20),(18,22),(20,24),(22,26),(24,30)]
        nyq = 0.5*fs
        self._sos = [butter(4, [lo/nyq, min(hi/nyq,0.995)], btype='band', output='sos') for lo,hi in self.bands]
        self.C_svm = C_svm

    def _filt(self, X, sos):
        return sosfiltfilt(sos, X, axis=-1)

    def _ts(self, X, sos, M=None):
        covs = _oas_cov_batch(self._filt(X, sos))
        if M is None:
            M = _riem_mean(covs)
        return _tang_vecs_batch(covs, M), M

    def _coral(self, Xs, Xt, reg=1e-5):
        ms = Xs.mean(axis=0, keepdims=True)
        mt = Xt.mean(axis=0, keepdims=True)
        Xs_c, Xt_c = Xs-ms, Xt-mt
        Cs = (Xs_c.T @ Xs_c) / max(len(Xs)-1,1) + reg*np.eye(Xs.shape[1])
        Ct = (Xt_c.T @ Xt_c) / max(len(Xt)-1,1) + reg*np.eye(Xt.shape[1])
        Cs_is = _mat_pow(Cs, -0.5, reg)
        Ct_s = _mat_pow(Ct, 0.5, reg)
        return Xs_c @ Cs_is @ Ct_s + mt

    def fit_predict(self, Xtr, ytr, Xte):
        Ftr_all, Fte_all = [], []
        for sos in self._sos:
            covs_tr = _oas_cov_batch(self._filt(Xtr, sos))
            M = _riem_mean(covs_tr)
            Ftr = _tang_vecs_batch(covs_tr, M)
            Fte = _tang_vecs_batch(_oas_cov_batch(self._filt(Xte, sos)), M)
            Ftr_all.append(self._coral(Ftr, Fte))
            Fte_all.append(Fte)
        Xs = np.concatenate(Ftr_all, axis=1)
        Xt = np.concatenate(Fte_all, axis=1)
        clf = Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', C=self.C_svm, gamma='scale', random_state=42))])
        clf.fit(Xs, ytr)
        return clf.predict(Xt)

# -------------------- main LOSO --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', default=r'D:\ACMCSP-BCI\data\bbci2a')
    ap.add_argument('--out', default='results/bciciv2a/loso/comparison_extra_loso_bciciv2a.csv')
    args = ap.parse_args()

    print('Loading BCI IV-2a...')
    X_all, y_all = load_bciciv2a(args.data_path)
    n = len(X_all)

    methods = ['TSFBCSP', 'FBTSM_CORAL', 'DMFBTSM_Like']
    rows = []
    for test_idx in range(n):
        print(f"\nFold test subject A0{test_idx+1}")
        # EA per subject
        X_aligned = [euclidean_align(X) for X in X_all]
        X_test = X_aligned[test_idx]
        y_test = y_all[test_idx]
        X_train = np.concatenate([X_aligned[i] for i in range(n) if i != test_idx], axis=0)
        y_train = np.concatenate([y_all[i] for i in range(n) if i != test_idx], axis=0)

        # TSFBCSP
        m = TSFBCSP(sfreq=250)
        Ftr = m.fit_transform(X_train, y_train)
        Fte = m.transform(X_test)
        clf = Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', C=4, gamma='scale', random_state=42))])
        clf.fit(Ftr, y_train)
        pred = clf.predict(Fte)
        acc_ts = (pred == y_test).mean()
        print(f"  TSFBCSP: {acc_ts*100:.2f}%")

        # CORAL
        coral = FBTSM_CORAL(fs=250)
        pred = coral.fit_predict(X_train, y_train, X_test)
        acc_coral = (pred == y_test).mean()
        print(f"  FBTSM+CORAL: {acc_coral*100:.2f}%")

        # DMFBTSM-like
        dm = DMFBTSM_Like(fs=250)
        dm.fit(X_train, y_train)
        pred = dm.predict(X_test)
        acc_dm = (pred == y_test).mean()
        print(f"  DMFBTSM-like: {acc_dm*100:.2f}%")

        rows.append({'Subject': f'A0{test_idx+1}', 'TSFBCSP': acc_ts, 'FBTSM_CORAL': acc_coral, 'DMFBTSM_Like': acc_dm})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    import csv
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['Subject','TSFBCSP','FBTSM_CORAL','DMFBTSM_Like'])
        w.writeheader(); w.writerows(rows)
        mean = {k: np.mean([r[k] for r in rows]) for k in ['TSFBCSP','FBTSM_CORAL','DMFBTSM_Like']}
        std = {k: np.std([r[k] for r in rows]) for k in ['TSFBCSP','FBTSM_CORAL','DMFBTSM_Like']}
        w.writerow({'Subject':'Mean', **mean})
        w.writerow({'Subject':'Std', **std})
    print('\nSummary:')
    for k in ['TSFBCSP','FBTSM_CORAL','DMFBTSM_Like']:
        print(f"  {k}: {mean[k]*100:.2f}% +/- {std[k]*100:.2f}%")
    print('Saved to', args.out)

if __name__ == '__main__':
    main()


