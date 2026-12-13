# ReMSF-Net

Core reference code for the manuscript *"Multi-Scale Reparameterized Representation and Operating-Point-Aware Learning for Efficient Single-Lead ECG Atrial Fibrillation Screening"*.

## Repository Contents

This repository provides the reference code for the core components of the manuscript:

- `remsf_ecg/models/`: Network definitions and algebraic branch folding for **ReMSF-Net** (71,316 trainable -> 63,184 deployable parameters), **CMS-Net** (63,008), **EPC-Pre / EPC-Post** (64,112), and **InceptionTime-1D-Tiny** (79,204).
- `remsf_ecg/losses/opal.py`: **Operating-Point-Aware Loss (OPAL)** with hard-tail pairwise margins, partially gradient-decoupled readability scoring, logit-range regularization, and matched CE/BCE baselines.
- `remsf_ecg/preprocessing/`: **Acquisition-Domain Physical Gate (APG)** (`apg.py` and reference C biquad filter `bands.c`) executed in physical millivolts before z-score standardization (`signal.py`).
- `remsf_ecg/evaluation/`: Clinical rhythm and calibration metrics (`metrics.py`, including paired cluster bootstrap intervals) and retrospective specificity-floor empirical ROC evaluation (`specificity.py`).
- `tests/test_core.py`: Self-contained offline verification suite using synthetic 10 s (3,600 samples at 360 Hz) single-lead ECG waveforms.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Verification

Run the offline verification suite (no external datasets required):

```bash
python -m unittest discover -s tests -v
```

This checks:
1. Exact trainable and post-folding deployable parameter counts for all architectures.
2. Numerical equivalence between multi-branch training mode and algebraically folded inference mode for ReMSF-Net (`max |diff| < 1e-5` in float32).
3. OPAL forward and backward passes across `[A, N, O, U, X]` label types.
4. APG rejection of flatline, rail-clipped, and large-step signals alongside retention of clean synthetic ECG traces.
5. Tie-preserving empirical ROC specificity-floor readouts (`remsf_ecg/evaluation/specificity.py --self-test`).

You can also run the standalone ROC audit self-test directly:

```bash
python -m remsf_ecg.evaluation.specificity --self-test
```

## Public Datasets

All ECG recordings used in the study are publicly available from their original repositories (PhysioNet, DTU Data, Harvard Dataverse, and Nature Scientific Data; full DOI listing in Supplementary Table S1 of the manuscript). No raw ECG recordings are redistributed in this repository.

## License

Released under the MIT License (see `LICENSE`).
