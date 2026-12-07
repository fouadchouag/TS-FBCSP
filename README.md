# TS-FBCSP: Filter-Bank Tangent Space CSP with Euclidean Alignment

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reference implementation of **TS-FBCSP** — a Filter-Bank Tangent Space Common Spatial Pattern framework with Euclidean Alignment for **zero-calibration cross-subject** motor imagery EEG classification.

> **Manuscript:** *TS-FBCSP: A Filter-Bank Tangent Space Common Spatial Pattern Framework with Euclidean Alignment for Cross-Subject Motor Imagery EEG Classification*  
> Fouad Chouag, Abdallah Khababa — Ferhat Abbas University Sétif 1, Algeria  
> Status: revised manuscript (previously submitted to Journal of Neural Engineering; revised for submission to a new venue).

---

## Method overview

TS-FBCSP combines four stages:

1. **Euclidean Alignment (EA)** — per-subject whitening to reduce inter-subject covariance shift (no target-subject labels).
2. **Filter-bank decomposition** — 9 overlapping Butterworth bands (8–30 Hz, 4th order, zero-phase).
3. **Riemannian features** — per-band OAS-regularized covariance, tangent-space projection (SPD manifold).
4. **Classification** — concatenated tangent features classified with SVM-RBF (`C=4`, `gamma='scale'`).

A component ablation (paper, Section 5.8) confirms complementary contributions of EA, filter-bank decomposition, and tangent-space mapping.

---

## Results (LOSO cross-subject, EA enabled)

Values below are the reference results reported in the manuscript (mean ± std across subjects).

| Dataset | Subjects | Classes | TS-FBCSP | Best baseline (among compared) | Notes |
|---|---:|---:|---:|---:|---|
| BCI Competition IV 2a | 9 | 4 | **46.22% ± 15.47%** | FBCSP 43.17% | chance 25% |
| PhysioNet MI (EEGMMIDB) | 109 | 3 | **41.40% ± 9.92%** | FBCSP 42.99% / FB-RCSP-RA 42.97% | chance 33.33% |
| BNCI2014-002 | 14 | 2 | **62.07% ± 8.92%** | CSP/ACMCSP 60.86% | chance 50% |

> The reported numbers correspond to the strict LOSO protocol used in the paper. Raw per-subject CSV files in `results/` contain the detailed outputs.

### BCI IV-2a per-method LOSO (reference run)

| Method | Mean (%) | Std (%) |
|---|---:|---:|
| CSP | 39.70 | 13.48 |
| RCSP | 38.85 | 13.83 |
| MDM | 40.59 | 14.94 |
| ACMCSP | 40.24 | 15.43 |
| FBCSP | 43.17 | 19.22 |
| FB-ACMCSP | 41.28 | 17.95 |
| FB-RCSP-RA | 42.98 | 19.18 |
| **TS-FBCSP** | **46.22** | **16.41** |

---

## Repository structure

```text
features/        # CSP, RCSP, ACMCSP, FBCSP, FB-ACMCSP, FB-RCSP-RA, Riemannian, TS-FBCSP
experiments/     # LOSO / CV5 runners (BCI IV-2a, PhysioNet, BNCI2014-002)
results/         # per-subject CSV outputs
loader_bnci2014002.py
tsfbcsp_latency_report.txt
```

---

## Installation

```bash
git clone https://github.com/fouadchouag/ts-fbcsp.git
cd ts-fbcsp
pip install -r requirements.txt
```

**Requirements:** Python 3.11+, MNE, pyRiemann, scikit-learn, scipy, numpy.

---

## Datasets

### BCI Competition IV Dataset 2a
- 9 subjects, 4 MI classes (left hand, right hand, feet, tongue), 22 channels, 250 Hz.
- Download: https://www.bbci.de/competition/iv/
- Place in: `data/bbci2a/`

### PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)
- 109 subjects, 3 classes used (left/right/rest), 64 channels (22 selected), 160 Hz resampled to 250 Hz.
- Download: https://physionet.org/content/eegmmidb/
- Place in: `data/physionet/`

### BNCI2014-002
- 14 subjects, 2 classes, 15 channels.
- Download via MOABB/BNCI.

---

## Running experiments

### LOSO (cross-subject)

```bash
# BCI IV-2a
python experiments/run_all_loso.py --dataset bciciv2a --data_path data/bbci2a

# PhysioNet
python experiments/run_all_loso.py --dataset physionet --data_path data/physionet --n_classes 3 --max_train_per_subj 30

# BNCI2014-002
python experiments/run_loso_bnci2014002.py
```

### Within-subject 5-fold CV

```bash
python experiments/run_all_cv5.py --dataset bciciv2a --data_path data/bbci2a
python experiments/run_all_cv5.py --dataset physionet --data_path data/physionet --n_classes 3
```

---

## Reproducibility notes

- Use the same preprocessing (8–30 Hz bandpass for CSP/RCSP/MDM/ACMCSP; 9-band FB for FB methods), the same EA setting, and the same LOSO fold definition as in the scripts.
- `--max_train_per_subj` is used for PhysioNet LOSO to control training size/runtime; for BCI IV-2a use all trials (default).
- Some CSV files contain multiple appended runs; the manuscript reports the reference run (first block per subject). When re-running, save one run per file or separate run IDs.
- Latency depends on hardware/BLAS; see `tsfbcsp_latency_report.txt` for a measured benchmark on the development machine.

---

## Citation

If you use this code, please cite the manuscript (update status after acceptance):

```bibtex
@article{chouag2026tsfbcsp,
  title   = {TS-FBCSP: A Filter-Bank Tangent Space Common Spatial Pattern Framework with Euclidean Alignment for Cross-Subject Motor Imagery EEG Classification},
  author  = {Chouag, Fouad and Khababa, Abdallah},
  year    = {2026},
  note    = {Manuscript under revision}
}
```

## License

MIT — see [LICENSE](LICENSE).
