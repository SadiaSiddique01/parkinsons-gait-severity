# Participant-independent gait severity estimation in Parkinson's disease

Code and notebooks for the term-project report *"Participant-Independent Gait Severity Estimation in Parkinson's
Disease from Markerless 3D Motion"* (Sadia Siddique, ICS 502, KFUPM, December 2026; supervisor: Dr. Hamdi A. Al-Jamimi).
The project predicts the MDS-UPDRS item 3.10 gait score (0–3) from the 3D
walking sequences of the CARE-PD benchmark and asks three questions:

1. Do interpretable gait features predict the score better than **walking speed alone**?
2. How much of their information is **shared with speed**?
3. Do the models **transfer between capture systems** (video-based PD-GaM and motion-capture BMCLab)?

A frozen pretrained motion encoder (MixSTE) with a linear head is included as a learned-representation comparator.

## Notebooks

Run them in order. Each notebook starts with an **"At a glance"** table: what it does, why, the protocol, the
metrics, the key results, the files it writes and its run time.

| Notebook | What it does | Report | Run time |
|---|---|---|---|
| `01_data_and_features.ipynb` | Loads CARE-PD, computes 14 gait features + a no-steps flag per walk, checks the data | Sections III–IV, Figs. 1–4 | ~30 s (+ ~250 MB download on the first run) |
| `02_within_cohort_models.ipynb` | Speed-only and majority baselines, five classifiers, nested leave-one-participant-out on PD-GaM | Within-cohort table, Fig. 6 | ~35 min |
| `03_leakage_ablations_and_bmclab.ipynb` | Record- vs participant-wise splitting, feature importance, ablations, BMCLab, errors | Table S1, ablations, BMCLab and direct transfer | ~25 min |
| `04_speed_control_and_recording_level.ipynb` | Speed matching, speed residualization, recording level, cross-cohort diagnosis, first linear SVM | Speed-matched, residualization and recording-level tables, Fig. 7 | ~1 min (saved results) |
| `05_transfer_and_robustness.ipynb` | Wider-grid linear SVM, MixSTE vs speed, intervals, reverse transfer, standardization, robustness | Within-cohort and cross-cohort tables, supplementary tables | ~2 min (saved results) |
| `06_revision_analyses.ipynb` | Revision analyses from saved predictions: MixSTE at recording level and on speed-matched pairs, pooled vs per-participant scoring, pace ablation by metric, merged cross-cohort table, figures with all models, supplementary tables | Revised tables and Figs. 5–7 | ~3 min |
| `07_mixste_encoder.ipynb` | SMPL → 2D virtual views → frozen MixSTE embeddings → linear head (CARE-PD's fixed epochs and nested epochs) | MixSTE rows, Methods | ~1 min (the first run also builds the 2D views, a few minutes) |
| `08_carepd_rerun_three_seeds.ipynb` | CARE-PD's released MixSTE code, rerun on a SLURM cluster with three seeds: training curves, scores per seed, comparison with notebook 07 | MixSTE comparison | a few seconds (saved results) |

All times are for a 12-core laptop CPU. Notebooks 04–07 read saved results where training would be slow; delete the
corresponding file in `outputs/` to recompute it. Notebook 08 only reads saved results: its training took about 14 GPU-hours
per seed, and the job files are in `slurm/`.

**All notebooks are saved with their outputs, so the results can be read without running anything.** To run them, start with
notebook 01, which downloads the data. Notebooks 02–06 and 08 also run on their own, because the feature tables and
predictions they read are in `outputs/`. Notebook 07 needs the data downloaded by notebook 01.

## How to read the notebooks

Each notebook is organised in numbered sections (notebook 04 calls them Experiments, notebook 05 Tasks, notebook 06
uses letters). The table below goes from a topic of the report to the notebook section that produces it and the file
that holds the numbers.

| Report topic | Notebook | Section | Result files |
|---|---|---|---|
| Data, the 14 features, the no-steps flag, within-recording ICC | 01 | 2–3, 7–9, 12 "Summary: the numbers quoted in the report" | `outputs/features/*.csv` |
| Within PD-GaM: six classical models against the speed-only model | 02 | 22 "Summary of experiment E1", 23 "What the results say" | `e1_summary.csv`, `pred_*.csv` |
| Linear SVM (wider grid), MixSTE against speed, encoder against each classifier | 05 | Task 5, Task 1, Task 8 | `e5_encoder_summary.csv`, `e5_encoder_vs_classifiers.csv` |
| Splitting by walk against splitting by participant (leakage) | 03 | "E3. Splitting by walk instead of by person" | `e3_summary.csv` |
| Feature importance and the pace ablation | 03, 06 | "E2 conclusion", "Ablation results and conclusion"; 06 D | `e2_permutation.csv`, `ablation_summary.csv`, `e6_pace_ablation_paired.csv` |
| Speed-matched pairs | 04, 05, 06 | Experiment 1A; Task 3; 06 B | `e5_speed_matched_intervals.csv`, Fig. 7 (`fig12_speed_matched_with_mixste.png`) |
| Speed residualization | 04, 05 | Experiment 1B; Task 2 | `e1b_summary.csv`, `e5_residualization_intervals.csv` |
| Recording level (majority vote, probability averaging) | 04, 06 | Experiments 2A–2C; 06 A | `e2_aggregation_*.csv`, `e6_recording_level_*.csv` |
| BMCLab within cohort and direct transfer | 03, 04 | "E4 results and conclusion"; Experiment 3 and the E4 add-on | `e4_summary.csv` |
| Reverse transfer, per-cohort standardization, merged cross-cohort table | 05, 06 | Tasks 4 and 6; 06 E | `e5_reverse_summary.csv`, `e5_standardized_summary.csv`, `e6_cross_cohort_merged_table.csv` |
| Confusion matrices and error analysis | 03, 06 | "Error analysis: results and conclusion"; 06 F | `fig10_confusion_all_models_8models.png`, `fig11_people_balanced_accuracy.png` |
| MixSTE reproduction and the three-seed rerun of CARE-PD's code | 07, 08 | Steps 3–4 and "Summary"; sections 5–7 and "Summary" | `encoder_pred_mixste*.csv`, `e8_carepd_rerun_summary.csv` |
| Supplementary tables | 06 | 06 G | `outputs/tables/supplement_tables.tex` |

Intervals in notebooks 02 and 03 are on macro-F1 over scores 0–3 (CARE-PD's headline metric); notebook 05 recomputes them
on the report's primary metrics, macro-F1 over scores 0–2 and QWK.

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
| `outputs/predictions/` | Out-of-fold predictions and result tables. By notebook: 02 `pred_*`, `e1_summary.csv`; 03 `e3_*`, `e2_permutation*`, `e2_rf_importance.csv`, `ablation_*`, `e4_*`; 04 `e1b_*`, `e2_probs_*`, `e2_aggregation_*`, `new_speed_residualized_*`, `pred_svm_linear.csv`, `chosen_svm_linear.csv`; 05 `e5_*`; 06 `e6_*`; 07 `encoder_pred_*`; 08 `e8_*` |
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
