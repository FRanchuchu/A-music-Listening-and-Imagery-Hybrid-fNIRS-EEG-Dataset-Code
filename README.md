# LIFE: code for preprocessing and classification

Code accompanying the dataset descriptor **“LIFE: A music Listening and Imagery Hybrid fNIRS–EEG Dataset”**.

The dataset itself is not included here. It is available from Science Data Bank; this
repository contains only the code needed to rebuild the released feature files and to
reproduce the classification results reported in the paper.

## What is included

| Folder | Contents |
|---|---|
| `preprocess/` | EEG and fNIRS segmentation, preprocessing and feature extraction (1000 Hz segments; 10-s and 10-window variants) |
| `features/` | Neural–vascular coupling (NVC) features (100 ms PSD → SPM HRF → mutual information) |
| `classification/` | Classical classifiers (RF/SVM/LDA), deep models (EEGNet, fNIRSNet, EFNet), window-level ensembling and decision fusion |

Not included: statistical testing scripts, figure-rendering scripts, and exploratory or
ablation code. The scripts below regenerate the feature files and print the classification
values reported in the paper; the statistical tests, the figures and some quality-control
summaries were produced by separate code that is not part of this deposit, so they are not
guaranteed to be reproducible from this folder alone.

## Expected file layout

The scripts read a folder tree that mirrors the released dataset:

```
<deposit_root>/
├── data/                       released segments (as distributed)
│   ├── EEG/<subject>/sub-<id>_stage<N>_<condition>_eeg.mat
│   └── fNIRS/<subject>/sub-<id>_stage<N>_<condition>_fnirs.fif
├── Data/                       created by P001 (song/condition folders)
│   ├── EEG/song{1-6}_{rest|listen|imagery}/sub-<id>_stage<N>_<cond>_eeg.mat
│   └── fNIRS/song{1-6}_{rest|listen|imagery}/sub-<id>_stage<N>_<cond>_fnirs.fif
└── Process_Data_Features/
    ├── EEG/N1_0/{Process_data,Feature_data}
    ├── eeg_b10s/N1_0/{Process_data,Process_data_200Hz,Feature_data}
    ├── eeg_b10s_w10/N1_0/Feature_data
    ├── fNIRS/N1_0/{Process_data,Feature_data}
    ├── fnirs_b10s/N1_0/{Process_data,Feature_data}
    ├── fnirs_b10s_w10/N1_0/Feature_data
    └── nvc_b10s/N1_0/NVC_HRFMI
```

Each script resolves the deposit root as `Path(__file__).resolve().parents[2]`, so the `code/` folder must sit
beside `data/` inside the deposit; no other path configuration is needed.


The deposit does not include intermediate files. The scripts are listed in the order in which they were
applied, so each step can be checked against the previous one.

## Running order

```bash
# 1. Reorganise the released segments into song/condition folders
python preprocess/P001.py

# 2. EEG: preprocessing and features
python preprocess/eeg_b10s_parallel.py --workers 8     # first 10 s of each trial
python preprocess/eeg_w10_parallel.py  --workers 8     # ten windows per trial (ensembling)

# 3. fNIRS: preprocessing and features
python preprocess/fnirs_b10s_parallel.py --workers 8
python preprocess/fnirs_win10_parallel.py --workers 8

# 4. NVC features (needs the EEG 10-s files)
python features/nvc_b10s.py --workers 8

# 5. Classification
python classification/table4_state.py                  # listening vs imagery
python classification/table2_song.py                   # six-class song identity
python classification/dl_runner.py                     # EEGNet / fNIRSNet / EFNet
python classification/ensemble_3fold.py --task listen --eeg-dir  <.../eeg_b10s_w10/N1_0/Feature_data>
python classification/fusion_decision.py               # decision-level fusion
```

`ensemble_3fold.py` expects the ten-window feature folders (`*_w10`), because the reported
ensemble results are computed on window-level features; pass `--eeg-dir` / `--fnirs-dir`
explicitly (giving both produces the EEG–fNIRS ensemble).

## Evaluation protocol

* **Within subject** — each participant's trials are split into three folds by repetition:
  the first, second and third repetitions serve in turn as the test fold. Every fold
  contains one trial per class and each trial is tested exactly once. No window or row of a
  trial is shared between training and test.
* **Across subjects** — leave-one-subject-out.
* **Chance level** — 1/6 for six-class song identity, 1/2 for the listening-versus-imagery
  contrast.

## Which script produces which item in the paper

| Item in the paper | Produced by | Notes |
|---|---|---|
| Table 5 — listening versus imagery | `classification/table4_state.py` | RF / SVM / LDA, within and cross subject |
| Table 5 — deep-learning rows | `classification/dl_runner.py` | EEGNet, fNIRSNet, EFNet |
| Supplementary Table S2 — hyperparameters | `classification/dl_runner.py` | function defaults |
| Fig. 6 (numbers) — feature models | `classification/table2_song.py` | EEG, fNIRS, concatenation, NVC |
| Fig. 6 (numbers) — deep models | `classification/dl_runner.py` | same inputs as above |
| Fig. 6 (numbers) — ensembles | `classification/ensemble_3fold.py`, `classification/fusion_decision.py` | requires the `*_w10` folders |

The figures themselves are rendered outside this repository; the numbers above are what the
figure panels show.

## About the reported numbers

The values printed by these scripts are the values reported in the paper; they are produced
by the code and the released data, not hard-coded. If you change the feature folders, the
number of seeds or the classifier settings, the numbers will change accordingly.

## Environment

Python 3.12. See `requirements.txt` for the package versions used to produce the reported
results (PyTorch is only needed for the deep models).

## License

Code is released under the MIT License (see `LICENSE`). The dataset is distributed under
the terms stated on its Science Data Bank landing page.
