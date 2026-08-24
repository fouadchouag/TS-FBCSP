# TS-FBCSP: Filter-Bank Tangent Space CSP with Euclidean Alignment

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/Paper-JNE%202025-orange.svg)]()

Official implementation of **TS-FBCSP** — a Filter-Bank Tangent Space Common Spatial Pattern framework with Euclidean Alignment for zero-calibration cross-subject motor imagery EEG classification.

> **Paper:** *TS-FBCSP: A Filter-Bank Tangent Space Common Spatial Pattern Framework with Euclidean Alignment for Cross-Subject Motor Imagery EEG Classification*  
> Fouad Chouag, Abdallah Khababa — Ferhat Abbas University Sétif 1, Algeria

---

## Results Summary

| Dataset | Protocol | TS-FBCSP | Best Baseline | Latency |
|---|---|---|---|---|
| BCI IV-2a (9 subjects, 4 classes) | LOSO | **47.88%** | FBCSP 43.17% | 18.52 ms |
| PhysioNet (109 subjects, 3 classes) | LOSO | **42.36%** | RCSP 40.96% | 18.52 ms |

---

## Installation

```bash
git clone https://github.com/fouadchouag/TS-FBCSP
cd TS-FBCSP
pip install -r requirements.txt
```

**Requirements:** Python 3.11, MNE 1.6, pyRiemann 0.5, scikit-learn 1.4, scipy, numpy

---

## Datasets

### BCI Competition IV Dataset 2a
- 9 subjects, 4 MI classes, 22 channels, 250 Hz, 288 trials/subject
- Download: https://www.bbci.de/competition/iv/
- Place in: `data/bbci2a/`

### PhysioNet EEG Motor Movement/Imagery
- 109 subjects, 3 MI classes, 64 channels → 22 selected, 160 Hz → 250 Hz
- Download: https://physionet.org/content/eegmmidb/
- Place in: `data/physionet/`

---

## Running Experiments

### LOSO Cross-Subject Evaluation

```bash
# BCI IV-2a — all 8 methods
python experiments/run_all_loso.py \
    --dataset bciciv2a \
    --data_path data/bbci2a

# PhysioNet — all 8 methods
python experiments/run_all_loso.py \
    --dataset physionet \
    --data_path data/physionet \
    --n_classes 3 \
    --max_train_per_subj 30
```

### Within-Subject CV5 Evaluation

```bash
# BCI IV-2a
python experiments/run_all_cv5.py \
    --dataset bciciv2a \
    --data_path data/bbci2a

# PhysioNet
python experiments/run_all_cv5.py \
    --dataset physionet \
    --data_path data/physionet \
    --n_classes 3
```

### Run overnight (all experiments sequentially)

```bash
nohup bash -c "
python experiments/run_all_loso.py --dataset bciciv2a --data_path data/bbci2a && \
python experiments/run_all_cv5.py  --dataset bciciv2a --data_path data/bbci2a && \
python experiments/run_all_loso.py --dataset physionet --data_path data/physionet --n_classes 3 --max_train_per_subj 30 && \
python experiments/run_all_cv5.py  --dataset physionet --data_path data/physionet --n_classes 3
" > logs/run_all.log 2>&1 &
echo "PID: $!"
```

---

## `--max_train_per_subj` Parameter

### What it does

Limits the number of training trials **per subject** in the LOSO training pool.

```
LOSO training set = (N-1) subjects × trials/subject
With max_train_per_subj=M → (N-1) subjects × min(M, trials/subject)
```

### Why it is used for PhysioNet but NOT for BCI IV-2a

This parameter is **only relevant for PhysioNet LOSO**, for the following reasons:

| | BCI IV-2a | PhysioNet |
|---|---|---|
| Training subjects | 8 | 108 |
| Trials per subject | **288** | **~45** |
| Total training trials | 2,304 | 4,860 |
| Computation time/subject | ~10 s | ~84 s |
| Total LOSO time | ~1.5 min | ~2.5 h |

**For BCI IV-2a:** The dataset is already small (8 subjects × 288 = 2,304 trials). Computation completes in ~1.5 minutes. Applying `max_train_per_subj=30` would reduce training data from 2,304 to only 240 trials (−90%), severely degrading accuracy. Therefore `max_train_per_subj=0` (use all) is mandatory for BCI IV-2a.

**For PhysioNet:** With 108 training subjects × 45 trials = 4,860 trials, computation takes ~2.5 hours. Setting `max_train_per_subj=30` reduces to 108 × 30 = 3,240 trials (−33%), saving ~50 minutes while preserving inter-subject diversity. The impact on accuracy is minimal (~0.3–0.5 pp) because the diversity comes from the large number of subjects (108), not from the number of trials per subject.

> **Rationale:** In cross-subject LOSO, classification performance depends primarily on **subject diversity** in the training set, not on the total number of trials. With 108 training subjects, 30 trials per subject provides sufficient covariance structure for reliable Riemannian mean estimation and tangent space projection.

### Recommended values

| Dataset | Protocol | `--max_train_per_subj` | Reason |
|---|---|---|---|
| BCI IV-2a | LOSO | `0` (all) | Only 8 training subjects — use all 288 trials |
| BCI IV-2a | CV5 | `0` (all) | Within-subject, already few trials |
| PhysioNet | LOSO | `30` | Saves ~33% time, minimal accuracy impact |
| PhysioNet | CV5 | `0` (all) | Within-subject (~36 trials/fold — do not reduce) |

### Why CV5 should NOT use `--max_train_per_subj`

CV5 is a **within-subject** evaluation. Each subject has only ~45 trials, split into 5 folds:
- Training fold = ~36 trials
- Reducing further (e.g., `max=10`) leaves only 10 trials — insufficient for stable CSP and covariance estimation.

---

## Arguments Reference

### `run_all_loso.py`

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `bciciv2a` | Dataset: `bciciv2a` or `physionet` |
| `--data_path` | `data/bbci2a` | Path to dataset directory |
| `--n_classes` | `3` | Number of MI classes (auto-set to 4 for BCI IV-2a) |
| `--n_jobs` | `-1` | Parallel jobs (-1 = all cores) |
| `--methods` | `all` | Comma-separated methods or `all` |
| `--max_train_per_subj` | `0` | Max trials per training subject (0=use all). **Use 30 for PhysioNet only.** |

### `run_all_cv5.py`

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `bciciv2a` | Dataset: `bciciv2a` or `physionet` |
| `--data_path` | `data/bbci2a` | Path to dataset directory |
| `--n_classes` | `3` | Number of MI classes |
| `--n_folds` | `5` | Number of CV folds |
| `--methods` | `all` | Comma-separated methods or `all` |
| `--max_train_per_subj` | `0` | Max trials per fold (0=use all). **Not recommended for CV5.** |

---

## Available Methods

| Key | Method | Reference |
|---|---|---|
| `csp` | Common Spatial Pattern | Ramoser et al. 2000 |
| `acmcsp` | Adaptive Multi-Class CSP | Song & Yoon 2015 |
| `rcsp` | Regularized CSP (Ledoit-Wolf) | Lotte & Guan 2011 |
| `mdm` | Riemannian MDM | Barachant et al. 2012 |
| `fbcsp` | Filter-Bank CSP | Ang et al. 2008 |
| `fbacmcsp` | Filter-Bank ACMCSP | Chouag & Khababa 2026 |
| `fbrcspra` | Filter-Bank RCSP + Riemannian Alignment | Chouag & Khababa 2026 |
| `tsfbcsp` | **TS-FBCSP (proposed)** | This work |

---

## Filter Bank Specification

All filter-bank methods use identical 9-band decomposition:

| Band | Range (Hz) | BW (Hz) |
|---|---|---|
| B1 | 8–12 | 4 |
| B2 | 10–14 | 4 |
| B3 | 12–16 | 4 |
| B4 | 14–18 | 4 |
| B5 | 16–20 | 4 |
| B6 | 18–22 | 4 |
| B7 | 20–24 | 4 |
| B8 | 22–26 | 4 |
| B9 | 24–30 | 6 |

**Filter type:** 4th-order Butterworth zero-phase IIR (`scipy.signal.sosfiltfilt`).  
Applied uniformly to all methods for fair comparison.

---

## Reproducibility

All experiments are fully deterministic:
- `random_state=42` in all stochastic operations
- `scipy sosfiltfilt` (zero-phase, no randomness)
- Results resume automatically if interrupted (CSV append mode)

```bash
# Verify your results match the paper
python experiments/verify_results.py --dataset bciciv2a
python experiments/verify_results.py --dataset physionet
```

---

## Citation

```bibtex
@article{chouag2025tsfbcsp,
  title   = {TS-FBCSP: A Filter-Bank Tangent Space Common Spatial Pattern Framework 
             with Euclidean Alignment for Cross-Subject Motor Imagery EEG Classification},
  author  = {Chouag, Fouad and Khababa, Abdallah},
  journal = {Journal of Neural Engineering},
  year    = {2026}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
