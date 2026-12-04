#!/bin/bash
# Step 4. CARE-PD's own training + leave-one-participant-out test for ONE view, all 30 folds.
# Their command and their tuned settings file, unchanged. Submit from ~/carepd_replication:
#     cd ~/carepd_replication
#     sbatch -J carepd_backright --export=ALL,VIEW=backright jobs/04_train_view.sbatch
#     sbatch -J carepd_sideright --export=ALL,VIEW=sideright jobs/04_train_view.sbatch   # only after fold-1 time is known
# Time: unknown until fold 1 finishes -> read it with:  grep "run time" logs/carepd_backright_*.out
# Back-right trains 25 epochs per fold, side-right 63 (so side-right takes about 2.5x longer).
# Exactly ONE GPU: with more, their code silently switches to multi-GPU (DataParallel).
#SBATCH -J carepd_view
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH --requeue
#SBATCH --open-mode=append
set -eo pipefail
: "${VIEW:?set VIEW=backright or VIEW=sideright}"
SEED="${SEED:-0}"      # 0 = their default; each seed writes to its own folder (--this_run_num = seed)
case "$VIEW" in
  backright) CFG=PDGAM_backright ;;
  sideright) CFG=PDGAM_sideright ;;
  *) echo "VIEW must be backright or sideright"; exit 1 ;;
esac

source ~/.bashrc
conda activate carepd
export WANDB_MODE=disabled                         # their code calls wandb; this keeps it offline, no account
cd ~/carepd_replication/CARE-PD                    # their output folder ./experiment_outs is relative to here

echo "== Record of this run"
echo "view $VIEW | seed $SEED | config $CFG | host $(hostname) | $(date)"
echo "commit $(git rev-parse HEAD)"
git diff --quiet HEAD && echo "CARE-PD code unchanged: OK" || { echo "!! CARE-PD code was changed:"; git diff --stat; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| GPUs', torch.cuda.device_count())"
cat ./configs/best_configs_augmented/Hypertune/mixste_${CFG}/0/best_params.json

echo "== Training and testing, 30 folds"
python eval_only.py \
  --backbone mixste \
  --config ${CFG}.json \
  --hypertune 0 \
  --cross_dataset_test 0 \
  --this_run_num $SEED \
  --seed $SEED \
  --num_folds -1 \
  --tuned_config ./configs/best_configs_augmented/Hypertune/mixste_${CFG}/0/best_params.json

echo "== Finished $(date)"
ls -la experiment_outs/Hypertune/mixste_${CFG}/$SEED/train_PD-GaM_test_PD-GaM_30fold/logits/ | tail -3
# If the job hits the 2-day limit, submit the same command again: finished folds are skipped
# automatically (their code checks total_results_fold<N>.pkl). Note it in the log: a resumed
# run is no longer the exact single-seed replication.
