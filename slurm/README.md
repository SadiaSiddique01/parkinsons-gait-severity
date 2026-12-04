# SLURM job files for the CARE-PD rerun (notebook 08)

These files ran CARE-PD's released MixSTE code on a SLURM cluster. They are kept as they were used. They are not needed
to read or rerun notebook 08, which works from the saved predictions and training logs in `outputs/predictions/e8_*`.

| File | What it does | Where it ran | Time |
|---|---|---|---|
| `01_setup.sh` | Gets CARE-PD at commit `9bc22b0`, builds the environment, checks the data and the encoder weights | login node | ~30 min |
| `02_preprocess.sbatch` | CARE-PD's `smpl2h36m.py`: 3D walks to 2D views; then runs `03_compare_inputs.py` | 1 RTX 3090 | 50 s |
| `03_compare_inputs.py` | Compares CARE-PD's 2D views with those of notebook 07 | inside job 02 | seconds |
| `04_train_view.sbatch` | Trains and tests one view with one seed, all 30 folds | 1 RTX 3090 | ~4 h (back-right), ~10 h (side-right) |
| `05_combine.sbatch` | CARE-PD's own two-view combination and report | 1 RTX 3090 | ~1 min per seed |
| `environment_pip_freeze.txt` | Installed package versions | | |

The scripts expect the folder `~/carepd_replication/` with these files in `jobs/`. The training jobs were submitted as:

```bash
for SEED in 0 1 2; do for VIEW in backright sideright; do
  sbatch -J carepd_${VIEW}_s${SEED} --export=ALL,VIEW=$VIEW,SEED=$SEED jobs/04_train_view.sbatch
done; done
```

In the actual run the six jobs were queued one after another on two GPUs. Seed 0 must start first, because it writes the
clip cache that the other seeds read. `04_train_view.sbatch` stops if CARE-PD's code differs from the released commit.
