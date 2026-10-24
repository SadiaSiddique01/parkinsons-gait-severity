# Parkinson's gait severity from 3D walking data

ICS 502 Machine Learning term project, KFUPM. Sadia Siddique (202603280).

The project predicts the MDS-UPDRS item 3.10 gait score (0 to 3) of people with Parkinson's disease from the 3D
walking sequences of the CARE-PD dataset (PD-GaM cohort: 30 participants, 1,701 walks). Each walk is turned into 14
gait features, and the models are evaluated with leave-one-participant-out cross-validation, using the folds released
with CARE-PD.

## Contents

| Path | What it is |
|---|---|
| `notebooks/01_exploration.ipynb` | Loads the data, computes joint positions and the 14 gait features, and runs the data checks (Milestone 2 report, Sections 3 and 4) |
| `notebooks/02_models.ipynb` | Baselines, logistic regression, ordinal logistic regression, SVM, random forest and gradient boosting, with nested cross-validation and bootstrap confidence intervals (experiment E1) |
| `notebooks/03_milestone3_analyses.ipynb` | Record-wise versus participant-wise splitting (E3), feature importance (E2), ablations without speed, without the pace group and with the 9 consistent features, the second cohort BMCLab (E4), and the error analysis (Milestone 3 report, Sections 8 and 9) |
| `outputs/features/` | `pdgam_walks.csv` (one row per walk), `pdgam_features.csv` (the 14 features of every PD-GaM walk) and `bmclab_features.csv` (the same for BMCLab), written by notebook 1 |
| `outputs/figures/` | Figures 1 to 5 and 7 (facing direction), written by notebook 1; Figure 6 (all models compared), written by notebook 2; Figures 8 to 11 (feature importance, permutation importance, confusion matrices, per-person accuracy), written by notebook 3 |
| `outputs/predictions/` | The test prediction of every walk for each model (`pred_b1.csv`, `pred_lr.csv`, `pred_olr.csv`, `pred_svm.csv`, `pred_rf_seed42.csv` to `pred_rf_seed46.csv`, `pred_gb.csv`) and the summary table `e1_summary.csv`, written by notebook 2; the E3 (`e3_*`), E2 (`e2_*`), ablation (`ablation_*`) and BMCLab (`e4_*`) predictions and summaries, written by notebook 3 |
| `requirements.txt` | Python packages, with the versions used |

All three notebooks are saved with their outputs, so the results can be read without running anything.

## How to run

You need Python 3.12 or newer, and an internet connection for the first run.

```bash
git clone https://github.com/SadiaSiddique01/parkinsons-gait-severity.git
cd parkinsons-gait-severity
python3 -m venv .venv                # on Windows: python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Then open the notebooks in order and run all cells (Run > Run All Cells):

1. `notebooks/01_exploration.ipynb` first downloads the data (about 250 MB, see below; only on the first run) and then
   takes about one minute. It rewrites the files in `outputs/features/` and `outputs/figures/`.
2. `notebooks/02_models.ipynb` takes about 40 minutes on a 12-core laptop (longer on fewer cores). Most of it is the
   random forest, which is run with five seeds. For a quick check, set `RF_SEEDS = [42]` in section 19; the notebook
   then takes about 15 minutes. It rewrites the files in `outputs/predictions/` and Figure 6.
3. `notebooks/03_milestone3_analyses.ipynb` takes about 30 minutes on the first run; it saves the trained fold models
   in `outputs/models/` (ignored by git) and reuses them afterwards, so a second run takes a few minutes. It reads the
   E1 predictions written by notebook 2 and rewrites its own files in `outputs/predictions/` and Figures 8 to 11.

Notebook 2 can also be run on its own, because `outputs/features/pdgam_features.csv` is already in the repository. In
that case it downloads only the small fold file.

To run the notebooks from the command line instead:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_milestone3_analyses.ipynb
```

All random steps use the seed 42, so a new run gives the same numbers.

## Data

The data are not stored in this repository. Notebook 1 downloads them into `data/` and `assets/smpl/`, which git
ignores:

| File | Source |
|---|---|
| `PD-GaM_canonical.pkl`, `BMCLab_canonical.pkl`, `PD-GaM_30fold_participants.pkl`, `BMCLab_23fold_participants.pkl` | CARE-PD on Hugging Face: https://huggingface.co/datasets/vida-adl/CARE-PD |
| `SMPL_NEUTRAL.pkl` (the SMPL template body) | The CARE-PD code repository: https://github.com/TaatiTeam/CARE-PD |

CARE-PD is released for non-commercial research; its terms of use are on the Hugging Face page. The CSV files in
`outputs/` are derived from it and are shared here for the course assessment only. The SMPL body model has its own
licence (https://smpl.is.tue.mpg.de).

## Results of notebook 2 (experiment E1)

Macro-F1 over scores 0 to 3, pooled over the 1,701 test predictions, with 95% participant-bootstrap intervals:

| Model | Macro-F1 | 95% CI |
|---|---|---|
| B0: always the most common score | 0.158 | |
| B1: speed + no-steps flag (logistic regression) | 0.641 | 0.588 to 0.695 |
| Logistic regression, 15 inputs | 0.652 | 0.587 to 0.718 |
| Ordinal logistic regression (Frank and Hall) | 0.659 | 0.594 to 0.727 |
| SVM, RBF kernel | 0.652 | 0.591 to 0.714 |
| Random forest, 300 trees (seed 42; five seeds: 0.655 to 0.666) | 0.666 | 0.597 to 0.738 |
| Gradient boosting (`HistGradientBoostingClassifier`) | 0.660 | 0.591 to 0.728 |

None of the five models is clearly better than speed alone: the 95% intervals of their differences from B1 all
include zero. The full table with all metrics is in `outputs/predictions/e1_summary.csv`, and Figure 6 shows the same
results as a chart.

## Results of notebook 3 (Milestone 3)

- **Record-wise splitting inflates every model** (E3): splitting by walk instead of by participant raises macro-F1 by
  +0.055 (B1) to +0.106 (gradient boosting), every 95% interval above zero (`e3_summary.csv`).
- **The pace group carries most of the signal** (E2): shuffling speed, cadence, step length and step time lowers
  macro-F1 by 0.180 (logistic regression) and 0.160 (random forest); arm swing helps only for scores 0 vs 1; foot lift
  and the no-steps flag only for score 3 (`e2_permutation.csv`, Figures 8 and 9).
- **Ablations**: without the pace group, logistic regression scores 0.636 and the random forest 0.628, about the level
  of speed alone; the 9 consistent features score 0.655 and 0.672 (`ablation_summary.csv`).
- **BMCLab** (E4, macro-F1 over scores 0 to 2): within BMCLab, B1 scores highest (0.685); trained on PD-GaM and tested
  on BMCLab, B1 keeps 0.619 while the five models fall to 0.181 to 0.462 (`e4_summary.csv`).
- **Errors**: score 1 is the hardest to find (recall 0.51 to 0.59) and score 2 the least reliable prediction
  (precision 0.51 to 0.56); the score-3 walks are found through the no-steps flag only (Figures 10 and 11).

## Reference

V. Adeli et al., "CARE-PD: A multi-site anonymized clinical dataset for Parkinson's disease gait assessment," in
Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track, 2025. arXiv:2510.04312.
