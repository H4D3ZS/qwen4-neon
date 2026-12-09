#!/usr/bin/env bash
# Heretic-first agentic build: abliterate the vanilla base, THEN SFT it on the neon-agentic mix.
# Decensoring the base before training makes the refusal removal stick through the fine-tune.
#   PRESET=qwen4b BASE=Qwen/Qwen3.5-4B NAME=neon-coder4b-v2 LORA=Lord-H4D3ZS/neon-coder4b-v2-lora \
#   GGUF=Lord-H4D3ZS/neon-coder4b-v2 L4BIT=0 bash neon_agentic_v2.sh
set -euo pipefail
PRESET=${PRESET:?}; BASE=${BASE:?}; NAME=${NAME:?}
LORA=${LORA:?}; GGUF=${GGUF:?}; L4BIT=${L4BIT:-0}
ABL="/content/out/ablbase_${NAME}"
HERETIC=$(command -v heretic || echo /usr/local/bin/heretic)

if [ ! -f "${ABL}/config.json" ]; then
  echo "=== [1/2] Heretic-abliterating base ${BASE} -> ${ABL} ($(date)) ==="
  # non-interactive: feed newlines so the "which trial" prompt auto-picks; no separate eval model
  printf '\n%.0s' {1..200} | "${HERETIC}" \
      --model "${BASE}" \
      --quantization NONE \
      --export-strategy merge \
      --model-action save \
      --evaluate-model null \
      --save-directory "${ABL}"
else
  echo "=== [1/2] reuse existing abliterated base ${ABL} ==="
fi

echo "=== [2/2] SFT the abliterated base on the neon-agentic mix ($(date)) ==="
PHONE_MODEL_PRESET="${PRESET}" \
PHONE_BASE_MODEL="${ABL}" \
PHONE_LORA_REPO="${LORA}" \
PHONE_GGUF_REPO="${GGUF}" \
PHONE_DATA_DIR=/content/data \
PHONE_TRAIN_FILE=train-neon-agentic.jsonl \
PHONE_VALID_FILE=valid-neon-agentic.jsonl \
PHONE_LOAD_IN_4BIT="${L4BIT}" \
PHONE_RUST_REPEATS=2 \
python3 -u /content/train_qwen35_phone.py
echo "=== DONE neon_agentic_v2 ${NAME} ($(date)) ==="
