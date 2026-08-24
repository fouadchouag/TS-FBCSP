import numpy as np
from scipy.signal import butter, sosfiltfilt
from mne.decoding import CSP
from sklearn.preprocessing import LabelBinarizer
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_covariance


class FBRCSPRAFeatureExtractor:
    """FB-RCSP-RA — optimized with batch vectorized filtering."""

    def __init__(self, n_components=6, bands=None, sfreq=250, n_jobs=1):
        self.n_components = n_components
        self.sfreq        = sfreq
        self.bands = bands or [
            (8,12),(10,14),(12,16),(14,18),(16,20),
            (18,22),(20,24),(22,26),(24,30)
        ]
        self.csp_dict = {}
        self.ref_covs = {}
        self.classes_ = None

        # Pre-build Butterworth filters once — reused every call
        nyq = 0.5 * self.sfreq
        self._sos = {
            (l, h): butter(4,
                           [max(l / nyq, 0.005), min(h / nyq, 0.995)],
                           btype='band', output='sos')
            for l, h in self.bands
        }

    def _filter_band(self, X, l, h):
        # Vectorized over all trials at once (axis=-1) — replaces per-trial MNE loop
        return sosfiltfilt(self._sos[(l, h)], X, axis=-1)

    def _align(self, X_band, ref_cov=None):
        cov_est = Covariances(estimator='oas')
        covs    = cov_est.fit_transform(X_band)
        if ref_cov is None:
            ref_cov = mean_covariance(covs, metric='riemann')
        eigvals, eigvecs = np.linalg.eigh(ref_cov)
        eigvals = np.maximum(eigvals, 1e-10)
        W = eigvecs @ np.diag(eigvals**-0.5) @ eigvecs.T
        # Vectorized whitening: W @ trial for all trials at once
        return np.einsum('ij,njt->nit', W, X_band), ref_cov

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        lb    = LabelBinarizer()
        Y_bin = lb.fit_transform(y)
        for l, h in self.bands:
            X_band        = self._filter_band(X, l, h)
            X_al, ref_cov = self._align(X_band)
            self.ref_covs[(l,h)] = ref_cov
            self.csp_dict[(l,h)] = {}
            for i, cls in enumerate(self.classes_):
                csp = CSP(n_components=self.n_components, reg='ledoit_wolf',
                          log=True, norm_trace=False)
                csp.fit(X_al, Y_bin[:, i])
                self.csp_dict[(l,h)][cls] = csp
        return self

    def transform(self, X):
        feat_list = []
        for l, h in self.bands:
            X_band     = self._filter_band(X, l, h)
            X_al, _    = self._align(X_band, self.ref_covs[(l,h)])
            for cls in self.classes_:
                feat_list.append(self.csp_dict[(l,h)][cls].transform(X_al))
        return np.concatenate(feat_list, axis=1)

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)
