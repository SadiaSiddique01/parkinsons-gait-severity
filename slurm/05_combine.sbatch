#!/bin/bash
# Step 5. CARE-PD's own two-view combination (average the two views' walk logits, then argmax).
# Run only after BOTH step-4 jobs finished all 30 folds. Submit from ~/carepd_replication:
#     cd ~/carepd_replication && sbatch jobs/05_combine.sbatch
# Expected time: minutes. Nothing is trained here.
#SBATCH -J carepd_combine
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH --requeue
#SBATCH --open-mode=append
set -eo pipefail
source ~/.bashrc
conda activate carepd
export WANDB_MODE=disabled
cd ~/carepd_replication/CARE-PD
OUT=experiment_outs/Hypertune
SEED="${SEED:-0}"      # must match the seed of the two view jobs
echo "seed $SEED"

echo "== Safety check: both views finished all 30 folds (otherwise this step would start training)"
for CFG in PDGAM_backright PDGAM_sideright; do
  F=$OUT/mixste_${CFG}/$SEED/train_PD-GaM_test_PD-GaM_30fold/total_results_fold30.pkl
  [ -f "$F" ] && echo "found $F" || { echo "!! missing $F -> step 4 for $CFG is not finished. Stopping."; exit 1; }
done

echo "== Their combine step looks for a copy of each view's config here (normally written by their tuning run)"
for CFG in PDGAM_backright PDGAM_sideright; do
  mkdir -p $OUT/mixste_${CFG}/$SEED/config
  cp configs/mixste/${CFG}.json $OUT/mixste_${CFG}/$SEED/config/originalfile_${CFG}.json
done
git diff --quiet HEAD && echo "CARE-PD code unchanged: OK"

python eval_only.py \
  --backbone mixste \
  --hypertune 0 \
  --cross_dataset_test 0 \
  --this_run_num $SEED \
  --seed $SEED \
  --num_folds -1 \
  --combine_views_preds 1 \
  --views_path "Hypertune/mixste_PDGAM_backright/$SEED" "Hypertune/mixste_PDGAM_sideright/$SEED" \
  --tuned_config ./configs/best_configs_augmented/Hypertune/mixste_PDGAM_backright/0/best_params.json
# --tuned_config is only needed so their loader does not stop; all folds are already done,
# so nothing is trained with it (the safety check above guarantees that).

echo "== Their own report for the combined views"
find experiment_outs -path "*--*/$SEED/*" -name "last_report_allfolds*.txt" -exec sh -c 'echo "--- $1"; cat "$1"' _ {} \;
