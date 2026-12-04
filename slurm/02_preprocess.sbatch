#!/bin/bash
# Step 2. CARE-PD's own SMPL -> Human3.6M -> 2D conversion for PD-GaM (their script, unchanged).
# Submit from ~/carepd_replication:
#     cd ~/carepd_replication && sbatch jobs/02_preprocess.sbatch
# Expected time: minutes (exact time unknown). Writes the two 2D files the training reads.
#SBATCH -J carepd_prep
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH --requeue
#SBATCH --open-mode=append
set -eo pipefail
source ~/.bashrc
conda activate carepd
cd ~/carepd_replication/CARE-PD                    # their script uses paths relative to the repo root

echo "host $(hostname) | $(date) | commit $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python data/preprocessing/smpl2h36m.py -db PD-GaM

echo "== Output files"
ls -la assets/datasets/h36m/PD-GaM/
python - <<'EOF'
import numpy as np
d = "assets/datasets/h36m/PD-GaM/"
for v in ["backright", "sideright"]:
    z = np.load(d + f"h36m_3d_world2cam2img_{v}_floorXZZplus_30f_or_longer.npz", allow_pickle=True)
    k = z.files
    print(f"{v}: {len(k)} walks | first key {k[0]} | shape {z[k[0]].shape}")
print("(expect about 1,700 walks per view)")
EOF

echo "== Step 3: compare their 2D input with ours (reads only; the result does not block training)"
if [ -f ~/carepd_replication/ours/pdgam_h36m_views.npz ]; then
  python ~/carepd_replication/jobs/03_compare_inputs.py assets/datasets/h36m/PD-GaM ~/carepd_replication/ours/pdgam_h36m_views.npz || echo "(comparison script failed; training still goes ahead)"
else
  echo "our file ~/carepd_replication/ours/pdgam_h36m_views.npz not found; comparison skipped"
fi
