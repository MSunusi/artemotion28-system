#!/usr/bin/env bash
# Author: Sunusi Ibrahim Muhammad (https://github.com/MSunusi) -- MIT License
# =====================================================================================
#  ArtEmotion-28 on GCP -- the SAME file as on Kaggle (artemotion_pipeline.py); only the settings differ.
#  By default this VM trains the "gcp" job set (LoRA-fine-tuned LLMs) while Kaggle trains the "kaggle" set.
#
#    JOB_SET=gcp   bash run_gcp.sh                         # default: LLM jobs
#    JOB_SET=merge RESUME_ZIP="exp4.zip,kaggle.zip,gcp.zip" bash run_gcp.sh   # final combine, no training
#    FINAL_MODE=true JOB_SET=gcp bash run_gcp.sh           # evaluation phase (train + val)
#
#  Watch:    tail -f ~/arte_work/pipeline.log      tail -f ~/arte_work/logs/st1_*.log      nvidia-smi
#  Results:  ~/arte_work/ALL_RESULTS.zip
#  STOP THE VM WHEN DONE (billing):  gcloud compute instances stop arte-vm --zone=<your zone>
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")"
export WORK="${WORK:-$HOME/arte_work}"
export FINAL_MODE="${FINAL_MODE:-false}"
export JOB_SET="${JOB_SET:-gcp}"
export RESUME_ZIP="${RESUME_ZIP:-}"
mkdir -p "$WORK"

python3 -m pip install -q --upgrade "transformers>=4.51" peft accelerate scikit-learn scipy pandas pillow sentencepiece protobuf
nvidia-smi -L
# the VM image ships a torchaudio that breaks "import transformers" once torch/transformers change; the pipeline never uses audio
python3 -c "import torchaudio" 2>/dev/null || { echo "Removing a broken torchaudio (not needed)"; sudo python3 -m pip uninstall -y torchaudio || python3 -m pip uninstall -y torchaudio; }
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| transformers', transformers.__version__)"

export ARTE_CFG=$(python3 - <<'EOF'
import json, os
z = [p.strip() for p in os.environ.get("RESUME_ZIP", "").split(",") if p.strip()]
cfg = dict(
    WORK=os.environ["WORK"],
    REPO_DIR=os.path.join(os.environ["WORK"], "artemotion-28"),
    FINAL_MODE=os.environ["FINAL_MODE"].lower() == "true",
    JOB_SET=os.environ["JOB_SET"],
    RESUME_ZIP=z or None,
    JOB_TIME_BUDGET_MIN=600,
    MAX_TOTAL_HOURS=48,
    CPU_THREADS=8,
)
print(json.dumps(cfg))
EOF
)
echo "Config: $ARTE_CFG"
python3 artemotion_pipeline.py 2>&1 | tee "$WORK/pipeline.log"
echo "Finished. Results: $WORK/ALL_RESULTS.zip   Submissions: $WORK/submissions/"
