#!/bin/bash
# Fresh-VM bootstrap: pinned deps -> rebuild dataset -> train (auto-resumes from latest HF ckpt).
set -u
LOG=/content/pyre-v4/boot.log
mkdir -p /content/pyre-v4
exec >> "$LOG" 2>&1
echo "[boot] start $(date -u)"
export HF_TOKEN="$(cat /content/.hf_token)"
export HF_HUB_ENABLE_HF_TRANSFER=1

pip -q install -U "transformers==5.27.0" "datasets==5.2.0" "bitsandbytes==0.50.2" "xgrammar==0.2.9" \
  trl peft accelerate huggingface_hub hf_transfer safetensors pyarrow sentencepiece json5 structlog diffusers tiktoken || { echo "[boot] FAIL pip base"; exit 1; }
pip -q install -U --no-deps "unsloth==2026.12.5" "unsloth_zoo==2026.12.4" || { echo "[boot] FAIL pip unsloth"; exit 1; }
python3 -c "import torch,transformers,unsloth;print('[boot] torch',torch.__version__,'tf',transformers.__version__)" || { echo "[boot] FAIL import"; exit 1; }

if [ ! -f /content/pyre-v4/data/train-pyre-v4.jsonl ]; then
  python3 -u /content/scripts/compile_pyre_frontier_v4.py --output-dir /content/pyre-v4/data --scale 0.75 || { echo "[boot] FAIL compile"; exit 1; }
fi
wc -l /content/pyre-v4/data/*.jsonl
echo "[boot] launching training $(date -u)"
python3 -u /content/scripts/run_train.py >> /content/pyre-v4/train.log 2>&1
echo "[boot] run_train exited rc=$? $(date -u)"
