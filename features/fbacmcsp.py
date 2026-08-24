import numpy as np
from scipy.signal import butter, sosfiltfilt
from features.acmcsp import ACMCSPFeatureExtractor


class FBACMCSP:
    """
    Filter-Bank Adaptive Multi-Class Common Spatial Pattern (FB-ACMCSP).

    Decomposes EEG into multiple overlapping frequency sub-bands, then
    applies ACMCSP independently on each band. Features from all bands
    are concatenated before classification.

    Filter bank covers the mu and beta rhythms (8-30 Hz) with 9
    overlapping bands of 4 Hz bandwidth and 2 Hz step.

    Parameters
    ----------
    sfreq : float
        Sampling frequency of EEG signals (default: 250 Hz).
    n_components : int
        Number of CSP components per band (default: 6).
    alpha : float
        ACMCSP adaptation parameter (default: 0.5).
    """

    def __init__(self, sfreq=250, n_components=6, alpha=0.5):
        self.sfreq = sfreq
        self.n_components = n_components
        self.alpha = alpha

        # 9 overlapping sub-bands covering 8-30 Hz
        self.bands = [
            (8,  12),
            (10, 14),
            (12, 16),
            (14, 18),
            (16, 20),
            (18, 22),
            (20, 24),
            (22, 26),
            (24, 30)
        ]

        self.models = [
            ACMCSPFeatureExtractor(
                n_components=self.n_components,
                alpha=self.alpha
            )
            for _ in self.bands
        ]

        # Pre-build 4th-order Butterworth zero-phase filters (one per band).
        # Built once at construction → reused for every fit/transform call.
        nyq = 0.5 * self.sfreq
        self._sos = [
            butter(4,
                   [max(lo / nyq, 0.005), min(hi / nyq, 0.995)],
                   btype='band', output='sos')
            for lo, hi in self.bands
        ]

    def _filter_trials(self, X, band_idx):
        """
        Apply band-pass filter to all trials simultaneously.

        Replaces the original per-trial MNE filter_data loop with a single
        vectorised sosfiltfilt call over the time axis (axis=-1).
        Produces identical output to 4th-order zero-phase Butterworth
        filtering applied trial by trial, at a fraction of the cost.

        Parameters
        ----------
        X         : np.ndarray, shape (n_trials, n_channels, n_times)
        band_idx  : int  — index into self._sos / self.bands

        Returns
        -------
        X_band : np.ndarray, same shape as X
        """
        return sosfiltfilt(self._sos[band_idx], X, axis=-1)

    def fit_population(self, X_population):
        """
        Pass population covariance to all band-level ACMCSP models.

        Must be called BEFORE fit_transform() in LOSO evaluation.
        Each band-specific model receives the same population data
        (filtered per band) to compute its population covariance.

        Parameters
        ----------
        X_population : np.ndarray, shape (n_trials_total, n_channels, n_times)
            Raw (unfiltered) EEG from all training subjects concatenated.
        """
        for b, model in enumerate(self.models):
            X_pop_band = self._filter_trials(X_population, b)
            model.fit_population(X_pop_band)

    def fit_transform(self, X, y):
        """
        Fit all band-level ACMCSP models and extract concatenated features.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_times)
        y : np.ndarray, shape (n_trials,)

        Returns
        -------
        features : np.ndarray, shape (n_trials, n_bands * n_components)
        """
        features = []
        for b, model in enumerate(self.models):
            X_band = self._filter_trials(X, b)
            F = model.fit_transform(X_band, y)
            features.append(F)
        return np.concatenate(features, axis=1)

    def transform(self, X):
        """
        Apply fitted band-level ACMCSP models to extract features.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_times)

        Returns
        -------
        features : np.ndarray, shape (n_trials, n_bands * n_components)
        """
        features = []
        for b, model in enumerate(self.models):
            X_band = self._filter_trials(X, b)
            F = model.transform(X_band)
            features.append(F)
        return np.concatenate(features, axis=1)
