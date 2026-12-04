#!/bin/bash
# Step 1. One-time setup. Run on the LOGIN node (no GPU needed), from anywhere:
#     bash ~/carepd_replication/jobs/01_setup.sh 2>&1 | tee ~/carepd_replication/logs/01_setup.log
# Expected time: 20-30 min (mostly downloads and pip).
# What it does: gets CARE-PD's code at the exact commit, builds their environment,
# downloads PD-GaM + folds + their pretrained encoder weights. It does NOT edit any CARE-PD file.
set -eo pipefail
source ~/.bashrc                                   # cluster conda + package cache (see the cluster guide)

BASE=~/carepd_replication
COMMIT=9bc22b0258b15369cd8b62f2de20c70b3754349f    # the version we checked line by line
# md5 of the official Hugging Face PD-GaM.pkl (checked on the laptop against HF's published sha256, 21 Nov).
# Not the same file as our notebooks' PD-GaM_canonical.pkl: same walks, labels and body-joint rotations,
# but the canonical file has each walk's global position and facing direction normalised.
OUR_MD5=92884135f342f715ab4f5efd21b8ad7b

mkdir -p "$BASE/logs" && cd "$BASE"

echo "== 1. CARE-PD code at commit $COMMIT"
[ -d CARE-PD ] || git clone https://github.com/TaatiTeam/CARE-PD.git
cd CARE-PD
git checkout -q "$COMMIT"
echo "HEAD is $(git rev-parse HEAD)"
git diff --quiet HEAD && echo "code unchanged: OK" || { echo "WARNING: tracked files differ from the commit"; git diff --stat; }

echo "== 2. Environment 'carepd' (their README: Python 3.9.21, PyTorch 2.6.0 + CUDA 11.8)"
conda env list | grep -q '^carepd ' || conda create -n carepd python=3.9.21 -y
conda activate carepd
# Order: torch FIRST. Their requirements (timm, torch_dct) depend on torch; installed first, pip would
# pull the newest torch (2.8.0, CUDA 12) instead of their 2.6.0+cu118.
# torch 2.6.0+cu118 / torchvision 0.21.0+cu118: the exact official wheels, downloaded on the laptop from
# download.pytorch.org/whl/cu118 (faster) and copied to ../wheels; their NVIDIA libraries come from the cache.
WHEELS="$BASE/wheels"
if [ -f "$WHEELS/torch-2.6.0+cu118-cp39-cp39-linux_x86_64.whl" ]; then
  pip install "$WHEELS/torch-2.6.0+cu118-cp39-cp39-linux_x86_64.whl" "$WHEELS/torchvision-0.21.0+cu118-cp39-cp39-linux_x86_64.whl"
else
  pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
fi
# The cluster's package cache (Nexus) lacks torch_dct==0.1.6, so PyPI is added as an extra index
# (the cache stays first: direct internet from the cluster is very slow).
PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL} https://pypi.org/simple" pip install -r requirements.txt
python -c "import torch; v=torch.__version__; print('torch after requirements:', v); assert v=='2.6.0+cu118', 'torch was replaced'"
pip install huggingface_hub
pip freeze > "$BASE/logs/01_pip_freeze.txt"

echo "== 3. Import check (chumpy is the known risk with newer numpy)"
python -c "import numpy, torch, smplx; print('numpy', numpy.__version__, '| torch', torch.__version__, '| smplx OK')"
if ! python -c "import chumpy" 2>/dev/null; then
  echo "!! chumpy import failed with numpy $(python -c 'import numpy; print(numpy.__version__)') -> installing numpy<1.24 (the only environment change; recorded here)"
  pip install 'numpy<1.24'
  python -c "import chumpy, smplx, torch; print('chumpy OK after numpy pin')"
fi
echo "chumpy OK"

echo "== 4. Data: PD-GaM.pkl and the fold files (Hugging Face vida-adl/CARE-PD)"
mkdir -p assets/datasets
# PD-GaM.pkl was downloaded on the laptop from the same Hugging Face file (the cluster's internet is slow);
# the md5 check below confirms it. Only the small fold files come from Hugging Face here.
if [ -f "$BASE/downloads/PD-GaM.pkl" ]; then
  cp "$BASE/downloads/PD-GaM.pkl" assets/datasets/PD-GaM.pkl; PATTERNS='["folds/*"]'
else
  PATTERNS='["PD-GaM.pkl", "folds/*"]'
fi
PATTERNS="$PATTERNS" python - <<'EOF'
import json, os
from huggingface_hub import snapshot_download
p = snapshot_download("vida-adl/CARE-PD", repo_type="dataset", local_dir="assets/datasets",
                      allow_patterns=json.loads(os.environ["PATTERNS"]))
print("downloaded to", p)
EOF
ls -la assets/datasets assets/datasets/folds/UPDRS_Datasets
# Their loader uses this file if it exists; if it is missing it silently builds its own folds.
[ -f assets/datasets/folds/UPDRS_Datasets/PD-GaM_30fold_participants.pkl ] && echo "released 30-fold file found: OK" \
  || { echo "!! released fold file missing -> STOPPING (no jobs submitted)"; exit 1; }
THEIR_MD5=$(md5sum assets/datasets/PD-GaM.pkl | cut -d' ' -f1)
echo "PD-GaM.pkl md5: $THEIR_MD5 (official Hugging Face file: $OUR_MD5)"
if [ "$THEIR_MD5" = "$OUR_MD5" ]; then echo "official CARE-PD data file: OK"
else echo "!! md5 differs from the official file -> STOPPING (no jobs submitted). Check before going on."; exit 1; fi

echo "== 5. Pretrained encoder weights (their scripts/download_models.sh: Google Drive zip, unzipped in assets/)"
ZIP="$BASE/downloads/Pretrained_checkpoints.zip"
if [ ! -f assets/Pretrained_checkpoints/mixste/best_epoch_cpn_81f.bin ]; then
  if [ -f "$ZIP" ] && [ "$(stat -c %s "$ZIP")" = 1134579245 ]; then
    echo "using the laptop copy of the same zip (1,134,579,245 bytes); unzipping in assets/ as their script does"
    (cd assets && unzip -q -o "$ZIP")
  else
    bash scripts/download_models.sh
  fi
fi
[ -f assets/Pretrained_checkpoints/mixste/best_epoch_cpn_81f.bin ] && echo "MixSTE weights found: OK" \
  || { echo "!! MixSTE weights missing -> STOPPING (no jobs submitted)"; exit 1; }
find assets/Pretrained_checkpoints -type f -exec ls -la {} \; | tee "$BASE/logs/01_checkpoint_contents.txt"
echo "(check: encoder weights only, no per-fold classifier heads)"

echo "== Setup finished. Next: sbatch jobs/02_preprocess.sbatch"
