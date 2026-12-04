# Participant-independent gait severity estimation in Parkinson's disease

Code for the paper *"Participant-Independent Gait Severity Estimation in Parkinson's Disease from Markerless 3D
Motion"* (S. Siddique and H. A. Al-Jamimi, KFUPM). It predicts the MDS-UPDRS item 3.10 gait score (0–3) from the 3D
walking sequences of the CARE-PD benchmark and asks three questions:

1. Do interpretable gait features predict the score better than **walking speed alone**?
2. How much of their information is **shared with speed**?
3. Do the models **transfer between capture systems** (video-based PD-GaM and motion-capture BMCLab)?

A frozen pretrained motion encoder (MixSTE) with a linear head is included as a learned-representation comparator.

## Notebooks

Run them in order. Each notebook starts with an **"At a glance"** table: what it does, why, the protocol, the
metrics, the key results, the files it writes and its run time.

| Notebook | What it does | Paper | Run time |
|---|---|---|---|
| `01_data_and_features.ipynb` | Loads CARE-PD, computes 14 gait features + a no-steps flag per walk, checks the data | Sections III–IV, Figs. 1–5 | ~30 s (+ ~250 MB download on the first run) |
| `02_within_cohort_models.ipynb` | Speed-only and majority baselines, five classifiers, nested leave-one-participant-out on PD-GaM | Within-cohort table, Fig. 6 | ~35 min |
| `03_leakage_ablations_and_bmclab.ipynb` | Record- vs participant-wise splitting, feature importance, ablations, BMCLab, errors | Table S1, ablations, BMCLab and direct transfer | ~25 min |
| `04_speed_control_and_recording_level.ipynb` | Speed matching, speed residualization, recording level, cross-cohort diagnosis, first linear SVM | Tables VIII–XI, Fig. 7 | ~1 min (saved results) |
| `05_transfer_and_robustness.ipynb` | Wider-grid linear SVM, MixSTE vs speed, intervals, reverse transfer, standardization, robustness | Within-cohort and cross-cohort tables, Tables S1–S9 | ~2 min (saved results) |
| `06_revision_analyses.ipynb` | Revision analyses from saved predictions: MixSTE at recording level and on speed-matched pairs, pooled vs per-participant scoring, pace ablation by metric, merged cross-cohort table, figures with all models, supplementary tables | Revised tables and Figs. 6–7 | ~1.5 min |
| `07_mixste_encoder.ipynb` | SMPL → 2D virtual views → frozen MixSTE embeddings → linear head (CARE-PD's fixed epochs and nested epochs) | MixSTE rows, Methods | ~1 min (+ ~30 s first run) |
| `08_carepd_rerun_three_seeds.ipynb` | CARE-PD's released MixSTE code, rerun on a SLURM cluster with three seeds: training curves, scores per seed, comparison with notebook 07 | MixSTE comparison | a few seconds (saved results) |

All times are for a 12-core laptop CPU. Notebooks 04–07 read saved results where training would be slow; delete the
corresponding file in `outputs/` to recompute it. Notebook 08 only reads saved results: its training took about 14 GPU-hours
per seed, and the job files are in `slurm/`.

**All notebooks are saved with their outputs, so the results can be read without running anything.** To run them, start with
notebook 01, which downloads the data. Notebooks 02–06 and 08 also run on their own, because the feature tables and
predictions they read are in `outputs/`. Notebook 07 needs the data downloaded by notebook 01.

## Evaluation in short

- **Test data:** leave-one-participant-out on CARE-PD's released folds (30 PD-GaM participants, 1,701 walks; 23 BMCLab
  participants, 781 walks). Every walk is predicted once by a model that never saw its participant.
- **Validation data:** inside each outer fold, five participant groups (`StratifiedGroupKFold`) choose the settings;
  imputation, scaling and class weights are refitted on every training split.
- **Metrics:** macro-F1 over scores 0–2 and quadratic weighted kappa (primary), macro-F1 over scores 0–3 (CARE-PD's
  headline metric), all pooled over walks.
- **Uncertainty:** 95% participant-bootstrap intervals, 1,000 resamples, seed 42 (PD-GaM stratified for the two
  score-3 participants, BMCLab plain); a difference is *clear* when its paired interval excludes zero.

## Main results (PD-GaM, macro-F1 0–2 / QWK)

| Model | Macro-F1 (0–2) | QWK |
|---|---|---|
| Speed only (speed + no-steps flag) | 0.644 | 0.716 |
| Best classical model (linear SVM, wider grid) | 0.673 | 0.741 |
| Frozen MixSTE + linear probe | 0.685 | 0.732 |

No model is clearly better than speed alone on the primary metrics. MixSTE reproduces CARE-PD's published value
(macro-F1 0–3: 0.731 on the 1,700 walks CARE-PD evaluates, published ≈ 0.73). CARE-PD's own code, rerun with three seeds,
gives 0.730, 0.738 and 0.732 on the same walks (notebook 08). Details, intervals and the cross-cohort results are in the
notebooks.

## Setup

```bash
git clone https://github.com/SadiaSiddique01/parkinsons-gait-severity.git
cd parkinsons-gait-severity
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # PyTorch is only needed for notebook 07
jupyter lab
```

To run a notebook from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_within_cohort_models.ipynb
```

All random steps use seed 42; rerunning the notebooks reproduces the saved files byte for byte.

## Folders

| Folder | Content |
|---|---|
| `notebooks/` | The eight notebooks above |
| `outputs/features/` | Feature tables (one row per walk) written by notebook 01 |
| `outputs/predictions/` | Out-of-fold predictions and result tables; the prefix shows the notebook (`pred_*`, `e1`–`e4`: 02–04; `e5_`: 05; `e6_`: 06; `encoder_pred_*`: 07; `e8_`: 08) |
| `outputs/figures/` | All figures |
| `outputs/tables/` | Supplementary tables (LaTeX), written by notebook 06 |
| `outputs/encoder/` | Frozen MixSTE clip embeddings (computed once on a GPU; the code is in notebook 07) |
| `slurm/` | Job files of the cluster run reported in notebook 08; not needed to run the notebooks |
| `data/`, `assets/` | Downloaded data, SMPL model and large intermediate files (not in the repository) |

## Data availability

The project uses the public **CARE-PD** dataset (cohorts PD-GaM and BMCLab):

- Hugging Face: https://huggingface.co/datasets/vida-adl/CARE-PD
- Borealis Dataverse: https://doi.org/10.5683/SP3/TWIKMK

The data are not stored in this repository. Notebook 01 downloads the files it needs (about 250 MB) from the links below; no
account is needed.

| Item | Source | Terms |
|---|---|---|
| CARE-PD (SMPL pickles, fold files) | https://huggingface.co/datasets/vida-adl/CARE-PD | Non-commercial research use |
| SMPL template body | https://github.com/TaatiTeam/CARE-PD | SMPL licence, https://smpl.is.tue.mpg.de |
| Human3.6M joint regressor | CARE-PD repository (downloaded by notebook 07) | CARE-PD terms |
| MixSTE weights (`best_epoch_cpn_81f.bin`) and model code | CARE-PD pretrained checkpoints and `model/mixste/` | Original authors' terms |

The CSV files in `outputs/` are derived from CARE-PD. The code is released under the MIT licence (`LICENSE`).

## References

- V. Adeli *et al.*, "CARE-PD: A multi-site anonymized clinical dataset for Parkinson's disease gait assessment,"
  NeurIPS Datasets and Benchmarks Track, 2025. arXiv:2510.04312.
- J. Zhang, Z. Tu, J. Yang, Y. Chen and J. Yuan, "MixSTE: Seq2seq mixed spatio-temporal encoder for 3D human pose
  estimation in video," CVPR, 2022, pp. 13232–13242.
