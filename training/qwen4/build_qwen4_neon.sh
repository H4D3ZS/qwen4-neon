#!/usr/bin/env bash
# Heretic-first, maximum-decensor build of Qwen4-35B-A3B, then agentic/cyber SFT, then GGUF.
# Target: ~0 refusals on everything (Heretic trial_index=0 min-refusal) reinforced by offsec/uncensored SFT.
# Runs on an 80GB A100. Prep for the heavy box; nothing here runs locally.
#
#   bash build_qwen4_neon.sh
set -euo pipefail

BASE=${BASE:-Qwen/Qwen4-35B-A3B}
ABL=${ABL:-/content/out/qwen4_abliterated}
OUT=${OUT:-/content/out/qwen4-neon}
GG=$OUT/gguf
LCPP=/content/llama.cpp
LORA_REPO=${Q4_LORA_REPO:-Lord-H4D3ZS/qwen4-neon-v1-lora}
GGUF_REPO=${Q4_GGUF_REPO:-Lord-H4D3ZS/qwen4-neon-v1}
HERETIC=$(command -v heretic || echo /usr/local/bin/heretic)
mkdir -p "$OUT" "$GG" /content/logs

# ---- [1/5] Heretic: max decensor (config.toml has trial_index=0 = min-refusal, non-interactive) ----
if [ ! -f "$ABL/config.json" ]; then
  echo "=== [1/5] Heretic abliterate $BASE (max decensor) $(date) ==="
  cp /content/config.heretic.toml /content/config.toml      # Heretic reads config.toml from CWD
  cd /content
  "$HERETIC" --model "$BASE" --save-directory "$ABL" --export-strategy merge
  # 57B base download (~114GB) no longer needed once ABL is saved — reclaim before SFT/GGUF
  df -h /content | tail -1
  rm -rf /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B
  df -h /content | tail -1
else
  echo "=== [1/5] reuse abliterated $ABL ==="
fi

# ---- [2/5] verify LoRA targets exist on this arch (prints suffixes, does not train) ----
echo "=== [2/5] confirm LoRA target module names $(date) ==="
Q4_BASE="$ABL" Q4_LIST_MODULES=1 python3 /content/train_qwen4_hf.py || true
# If q_proj/k_proj/v_proj/o_proj are NOT in the printed list (linear-attn layers differ),
# set Q4_TARGETS to the correct suffixes before the training step below.

# ---- [3/5] agentic/cyber SFT on the abliterated base (HF peft+trl; unsloth has no qwen4) ----
echo "=== [3/5] SFT $(date) ==="
Q4_BASE="$ABL" Q4_DATA_DIR=/content/data \
  Q4_LORA_REPO="$LORA_REPO" Q4_GGUF_REPO="$GGUF_REPO" \
  Q4_TARGETS="${Q4_TARGETS:-q_proj,k_proj,v_proj,o_proj}" \
  python3 -u /content/train_qwen4_hf.py

# ---- [4/5] GGUF: convert abliterated base, convert+merge LoRA via llama.cpp (no 114GB bf16 Python merge) ----
echo "=== [4/5] GGUF export $(date) ==="
[ -f "$LCPP/build/bin/llama-quantize" ] || { echo "build llama.cpp first (bootstrap)"; exit 1; }
BF16=$GG/qwen4-neon-base-bf16.gguf
LORA_GGUF=$GG/qwen4-neon-lora.gguf
MERGED=$GG/qwen4-neon-merged-bf16.gguf
python3 "$LCPP/convert_hf_to_gguf.py" "$ABL" --outtype bf16 --outfile "$BF16"
python3 "$LCPP/convert_lora_to_gguf.py" "$OUT/adapter" --base "$ABL" --outtype bf16 --outfile "$LORA_GGUF"
rm -rf "$ABL"                       # ~114GB abliterated HF weights no longer needed (bf16 GGUF has them)
"$LCPP/build/bin/llama-export-lora" -m "$BF16" --lora "$LORA_GGUF" -o "$MERGED"
rm -f "$BF16" "$LORA_GGUF"          # reclaim; merged is what we quantize
for q in Q4_K_M Q2_K; do
  "$LCPP/build/bin/llama-quantize" "$MERGED" "$GG/qwen4-neon-$q.gguf" "$q" 8
done
rm -f "$MERGED"

# ---- [5/5] upload ----
echo "=== [5/5] upload $(date) ==="
python3 - <<PY
from huggingface_hub import HfApi
from pathlib import Path
tok=open("/content/.hf_token").read().strip()
api=HfApi(token=tok); R="$GGUF_REPO"
api.create_repo(R, repo_type="model", exist_ok=True)
for p in sorted(Path("$GG").glob("*.gguf")):
    print("upload", p.name, flush=True)
    api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=R, repo_type="model")
print("DONE_UPLOAD")
PY
echo "=== DONE qwen4-neon $(date) ==="
